"""Ring 2 (substrate): USearch Disk HNSW Vector Store & PolDense-68M ONNX Dense Encoder."""
from __future__ import annotations

import asyncio
import inspect
import os
import sqlite3
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import xxhash
from tokenizers import Tokenizer
from usearch.index import Index

from atlas_memory.math.cpp23.bridge import cpp23_vector_whiten
from atlas_memory.math.manifolds import DeterministicFallbackEncoder
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import (
    EPISTEMIC_STATUS_FIELD,
    SUPERSEDED_FLAG_FIELD,
    EpistemicStatus,
    as_float32_vector,
    is_record_active,
    record_epistemic_status,
    resolve_epistemic_status,
    stamp_epistemic_status,
)
from atlas_memory.spec.errors import EncoderUnavailableError, InvariantViolation
from atlas_memory.spec.models import HERMES_DEFAULT_SESSION, HERMES_GLOBAL_SESSION, MemoryRecord, VectorHit
from atlas_memory.spec.paths import resolve_atlas_data_root
from atlas_memory.spec.protocols import bind_encoder_provider
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import normalize_stored_text


def _normalize_query_text(text: str) -> str:
    """Canonical retrieval-query form: trim + lowercase + collapse all whitespace."""
    return " ".join(str(text or "").strip().lower().split())


def _query_cache_key_from_norm(norm: str) -> int:
    """xxh3-64 of an already-normalized query (single source of the key formula)."""
    return xxhash.xxh3_64_intdigest(norm.encode("utf-8"))


def _query_cache_key(text: str) -> int:
    """Return the stable ONNX-query-cache key after trim/lower/whitespace collapse."""
    return _query_cache_key_from_norm(_normalize_query_text(text))


ENV_MODEL_DIR = "ATLAS_EMBED_MODEL_DIR"
DEFAULT_MODEL_DIR = resolve_atlas_data_root() / "models" / "poldense68"

# V362-T4: QUERY_PREFIX / STS_PREFIX usunięte — zero odwołań w src/scripts/tests
# (prefiks query ortogonalizował zapytania względem korpusu indeksowanego encode()).
ONNX_RELPATH = "onnx/model.onnx"
TOKENIZER_RELPATH = "tokenizer.json"
CONFIG_RELPATH = "config.json"

_SESSION_CACHE: dict[Path, tuple[Any, str]] = {}
_SESSION_CACHE_LOCK = threading.Lock()

# V88b/T7: uniwersalny korpus centrowania (post-hoc centering osadzeń). Frazy są
# tematycznie neutralne i różnorodne (pol. + ang., 15 rekordów) — średnia z nich
# estymuje anizotropowy komponent wspólny PolDense-68M bez zależności od domeny
# użytkownika i bez wczytywania czegokolwiek poza repo (zero hardcodowanych ścieżek).
DEFAULT_CENTERING_CORPUS: tuple[str, ...] = (
    "konfiguracja serwera nginx jako reverse proxy dla ruchu http",
    "raport finansowy kwartalny przychody koszty zysk",
    "trening silowy plan tygodniowy dla początkujących",
    "pogoda jutro opady deszczu temperatura wiatr",
    "recenzja książki science fiction o podróżach kosmicznych",
    "testy obciążeniowe api apache bench przepustowość",
    "montaż półki ściennej kołki rozporowe wkrętarka",
    "pieczenie chleba na zakwasie przepis domowy",
    "aktualizacja sterownika amd rocm linux",
    "wakacje nad morzem plaża wladyslawowo atrakcje",
    "restart usługi atlas-memory przez systemctl",
    "stan pamięci ATLAS w bazie SQLite katalog domowy",
    "sleep cycle consolidation gc węzłów grafu",
    "zapis faktu klucz fact confidence",
    "pomiar recall mediana 12 ms 512d poldense68 cpu",
)

# Kolejność ma znaczenie: to jest to, co raportujemy użytkownikowi/Orchestratorowi.
REQUIRED_ARTIFACTS = (ONNX_RELPATH, TOKENIZER_RELPATH, CONFIG_RELPATH)

_ENV_INTRA = os.environ.get("ATLAS_ONNX_INTRA_OP_THREADS", "")

def expected_intra_threads() -> int:
    """Jedno źródło prawdy dla intra_op (kontrakt v225 + determinizm baterii)."""
    if _ENV_INTRA.strip().isdigit():
        return max(1, int(_ENV_INTRA))
    return min(2, os.cpu_count() or 2)

DEFAULT_INTRA_OP_THREADS = expected_intra_threads()
DEFAULT_MAX_LENGTH = 512
NORM_EPS = 1e-12
# Single-flight: wtórny miss czeka na wniesienie właściciela; po tym czasie liczy sam
# (zabezpieczenie przed zawieszonym producentem, nie skraca poprawnego inference).
_QUERY_INFLIGHT_WAIT_S = 5.0

_GLOBAL_ORT_SESSIONS: dict[str, OnnxDenseEncoder] = {}
_GLOBAL_ORT_LOCK = threading.Lock()

def get_shared_onnx_dense_encoder(
    dimension: int | None = None,
    model_dir: str | None = None,
    lazy_init: bool = True,
    *,
    intra_op_num_threads: int = DEFAULT_INTRA_OP_THREADS,
    max_length: int = DEFAULT_MAX_LENGTH,
    corpus_centering: bool = True,
    centering_corpus: Sequence[str] | None = None,
) -> OnnxDenseEncoder:
    """Global singleton instance of OnnxDenseEncoder per-PID (F-84)."""
    resolved_dir = str(resolve_model_dir(model_dir))
    cache_key = f"{resolved_dir}:{dimension}:{intra_op_num_threads}:{corpus_centering}"
    with _GLOBAL_ORT_LOCK:
        if cache_key in _GLOBAL_ORT_SESSIONS:
            return _GLOBAL_ORT_SESSIONS[cache_key]
        enc = OnnxDenseEncoder(
            dimension=dimension,
            model_dir=resolved_dir,
            lazy_init=lazy_init,
            intra_op_num_threads=intra_op_num_threads,
            max_length=max_length,
            corpus_centering=corpus_centering,
            centering_corpus=centering_corpus,
        )
        _GLOBAL_ORT_SESSIONS[cache_key] = enc
        return enc


def resolve_model_dir(model_dir: str | None = None) -> Path:
    """Kolejność rozwiązywania katalogu modelu: argument → ENV → resolve_atlas_data_root()."""
    if model_dir:
        return Path(model_dir).expanduser()
    env_value = os.environ.get(ENV_MODEL_DIR, "").strip()
    if env_value:
        return Path(env_value).expanduser()
    return resolve_atlas_data_root() / "models" / "poldense68"

def missing_artifacts(directory: Path) -> list[str]:
    """Zwraca listę brakujących plików wymaganych przez enkoder (pusta = OK)."""
    directory = Path(directory)
    return [rel for rel in REQUIRED_ARTIFACTS if not (directory / rel).is_file()]

class OnnxDenseEncoder:
    """Dense encoder ONNX (CLS pooling + L2) z leniwą sesją i twardym kontraktem wymiaru."""

    def __init__(
        self,
        dimension: int | None = None,
        model_dir: str | None = None,
        lazy_init: bool = True,
        *,
        intra_op_num_threads: int = DEFAULT_INTRA_OP_THREADS,
        max_length: int = DEFAULT_MAX_LENGTH,
        corpus_centering: bool = True,
        centering_corpus: Sequence[str] | None = None,
    ) -> None:
        self._dimension = int(dimension) if dimension is not None else None
        self.model_dir = str(model_dir) if model_dir else None
        self.intra_op_num_threads = max(1, int(intra_op_num_threads))
        self.max_length = max(1, int(max_length))

        self._session = None
        # Normalized-key LRU for retrieval queries: aliases share one bounded entry.
        self._query_cache: OrderedDict[int, tuple[str, np.ndarray]] = OrderedDict()
        self._query_cache_max: int = 4096
        self._inflight: dict[int, threading.Event] = {}
        self._encode_cache: OrderedDict[int, tuple[str, np.ndarray]] = OrderedDict()
        self._encode_cache_max: int = 1024
        self._pad_id: int = 0
        self._tokenizer = None
        self._output_name = "embedding"
        self._has_token_type_ids: bool | None = None
        # V366 IOBinding: prealokowane bufory OrtValue (zero-copy wejścia/wyjścia sesji)
        self._output_ndim: int = 0
        self._iobinding: Any = None
        self._iobinding_enabled: bool = False
        # R2-3: OrtIoBinding NIE jest thread-safe — wspólny binding na 8 wątkach dawał
        # uszkodzone bufory wyjścia (identyczne/driftujące wektory). Wiązanie per wątek.
        self._tls = threading.local()
        self._initialized = False
        self._lock = threading.RLock()

        # V88b/T7/V225 (F-90): post-hoc centering (odjęcie średniej korpusu + renormalizacja L2).
        # Włączone domyślnie w V225 dla PolDense-68M w celu likwidacji kolapsu anizotropowego.
        self._centering_enabled = bool(corpus_centering)
        self._centering_corpus: list[str] = list(
            centering_corpus or (DEFAULT_CENTERING_CORPUS if corpus_centering else ())
        )
        self._centering_mean: np.ndarray | None = None

        if not lazy_init:
            self._initialize()

    # ------------------------------------------------------------------ setup
    @property
    def session(self) -> Any:
        """Natywna sesja ONNX Runtime (inicjalizuje leniwie jeśli potrzeba)."""
        if self._session is None:
            self._initialize()
        return self._session

    @property
    def dimension(self) -> int | None:
        """Wymiar wektora wykryty z modelu (None dopóki sesja nie jest zainicjalizowana)."""
        return self._dimension

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @property
    def resolved_model_dir(self) -> Path:
        return resolve_model_dir(self.model_dir)

    @property
    def model_path(self) -> Path:
        return self.resolved_model_dir / ONNX_RELPATH

    def _initialize(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return

            directory = self.resolved_model_dir
            missing = missing_artifacts(directory)
            if missing:
                raise EncoderUnavailableError(
                    f"Brak artefaktów enkodera w {directory}: {', '.join(missing)}. "
                    f"Skopiuj model (onnx/model.onnx, tokenizer.json, config.json) albo ustaw "
                    f"{ENV_MODEL_DIR}. Enkoder nie ma fallbacku."
                )

            config = native_json.loads((directory / CONFIG_RELPATH).read_text(encoding="utf-8"))
            hidden_size = config.get("hidden_size")
            if not isinstance(hidden_size, int) or hidden_size <= 0:
                raise EncoderUnavailableError(
                    f"config.json w {directory} nie zawiera poprawnego 'hidden_size': {hidden_size!r}"
                )
            if self._dimension is not None and self._dimension != hidden_size:
                raise ValueError(
                    f"Wykryty wymiar modelu ({hidden_size}) != wymiar oczekiwany ({self._dimension}). "
                    "Odmawiam cichego obcięcia/uzupełnienia wektora — popraw konfigurację kolekcji."
                )
            self._dimension = hidden_size

            onnx_path = (directory / ONNX_RELPATH).resolve()
            with _SESSION_CACHE_LOCK:
                if onnx_path in _SESSION_CACHE:
                    session, output_name = _SESSION_CACHE[onnx_path]
                else:
                    session_options = ort.SessionOptions()
                    session_options.intra_op_num_threads = self.intra_op_num_threads
                    session_options.inter_op_num_threads = 1
                    session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    session_options.enable_cpu_mem_arena = True
                    session_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                    session = ort.InferenceSession(
                        str(onnx_path),
                        sess_options=session_options,
                        providers=["CPUExecutionProvider"],
                    )
                    input_names = [i.name for i in session.get_inputs()]
                    for required in ("input_ids", "attention_mask"):
                        if required not in input_names:
                            raise EncoderUnavailableError(
                                f"Graf ONNX nie ma wejścia '{required}' (ma: {input_names})"
                            )
                    output_shape = session.get_outputs()[0].shape
                    graph_dim = output_shape[-1] if isinstance(output_shape[-1], int) else None
                    if graph_dim is not None and graph_dim != hidden_size:
                        raise ValueError(
                            f"Graf ONNX zwraca wymiar {graph_dim}, a config.json deklaruje {hidden_size}."
                        )
                    output_name = session.get_outputs()[0].name
                    _SESSION_CACHE[onnx_path] = (session, output_name)

            pad_id = int(config.get("pad_token_id", 0))
            tokenizer = Tokenizer.from_file(str(directory / TOKENIZER_RELPATH))
            tokenizer.enable_truncation(max_length=self.max_length)
            tokenizer.no_padding()

            # Publikujemy dopiero kompletny, spójny stan.
            self._pad_id = pad_id
            self._session = session
            self._output_name = output_name
            self._tokenizer = tokenizer
            # IOBinding: wiążemy prealokowane bufory OrtValue, gdy graf zwraca float32 2D/3D
            graph_out_shape = session.get_outputs()[0].shape
            self._output_ndim = len(graph_out_shape) if isinstance(graph_out_shape, (list, tuple)) else 0
            output_type = str(session.get_outputs()[0].type)
            if output_type == "tensor(float)" and self._output_ndim in (2, 3):
                try:
                    session.io_binding()
                    self._iobinding_enabled = True
                except (RuntimeError, ValueError) as exc:
                    self._iobinding_enabled = False
                    log_event("substrate.vector_index", "DEBUG", "IOBinding unavailable: %s", exc)
            else:
                self._iobinding_enabled = False
            self._initialized = True

    # ------------------------------------------------------------- centering
    @property
    def corpus_centering(self) -> bool:
        """Czy post-hoc centering (odjęcie średniej korpusu + L2) jest włączony."""
        return self._centering_enabled

    def enable_corpus_centering(self, corpus: Sequence[str] | None = None) -> None:
        """Włącza post-hoc centering osadzeń (V88b/T7).

        `corpus` (None = wbudowany DEFAULT_CENTERING_CORPUS) ESTYMUJE średnią
        anizotropowego komponentu wspólnego. Transform jest przyłożony do wszystkich
        wyjść identycznie, więc kosinus dwóch wyjść = kosinus centrowany. UWAGA:
        zmienia przestrzeń wektorową — istniejąca kolekcja wymaga re-embedu.
        """
        corpus = corpus or DEFAULT_CENTERING_CORPUS
        self._centering_corpus = [str(t) for t in corpus]
        self._centering_enabled = True
        self._centering_mean = None  # wymuś re-fit przy najbliższym wywołaniu


    def _fit_centering_mean(self) -> None:
        """Osadza korpus centrowania RAW (bez transformu) i estymuje średnią."""
        with self._lock:
            if self._centering_mean is not None:
                return
            directory = self.resolved_model_dir
            center_file = directory / "isotropic_center.npy"
            if center_file.is_file():
                try:
                    arr = np.load(str(center_file))
                    if self._dimension is None or arr.shape == (self._dimension,):
                        self._centering_mean = arr.astype(np.float32)
                        return
                except (OSError, ValueError) as exc:
                    log_event("substrate.vector_index", "DEBUG", "isotropic_center load skipped: %s", exc)

            if not self._centering_corpus:
                self._centering_mean = None
                return
            raw = self._infer(list(self._centering_corpus))
            mean = raw.mean(axis=0)
            # V225 / F-90: Nie normalizujemy do sfery jednostkowej! Średnia musi wyznaczać
            # rzeczywisty środek ciężkości stożka w R^512, aby (v - mu) zerowało komponent anizotropowy.
            self._centering_mean = mean.astype(np.float32)
            tmp_file = center_file.with_name(center_file.name + ".tmp")
            try:
                np.save(str(tmp_file), self._centering_mean)
                os.replace(str(tmp_file), str(center_file))
            except OSError as exc:
                log_event("substrate.vector_index", "DEBUG", "isotropic_center save skipped: %s", exc)

    def _apply_post_hoc(self, matrix: np.ndarray) -> np.ndarray:
        """Odjęcie średniej korpusu + renormalizacja L2 (post-hoc, bez zmiany wymiaru)."""
        if self._centering_mean is None:
            return matrix
        centered = matrix - self._centering_mean[None, :]
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        return centered / np.maximum(norms, NORM_EPS)

    # -------------------------------------------------------------- io_binding
    def _thread_binding(self) -> Any:
        """Zwraca per-wątkowy OrtIoBinding (OrtIoBinding nie jest thread-safe)."""
        binding = self._tls.__dict__.get("binding")
        if binding is not None:
            return binding
        session = self._session
        if session is None or not self._iobinding_enabled:
            return None
        try:
            binding = session.io_binding()
        except (RuntimeError, ValueError) as exc:
            self._iobinding_enabled = False
            log_event("substrate.vector_index", "DEBUG", "thread-local IOBinding unavailable: %s", exc)
            return None
        self._tls.binding = binding
        return binding

    def _infer_iobinding(
        self,
        session: Any,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        has_tti: bool,
        n_rows: int,
    ) -> np.ndarray | None:
        """V366: przebieg ONNX przez IOBinding (bind CPU wejść/wyjścia sesji).

        Wejścia wiązane przez ``bind_cpu_input``, wyjście przez ``bind_output`` na
        CPU i odczyt ``binding.get_outputs()`` (ORT 1.20+ zwraca None z
        ``run_with_iobinding``). Zwraca
        macierz float64 identyczną z ``session.run([output], feed)`` — ten sam
        graf, ten sam feed — albo ``None``, gdy binding niedostępny lub którykolwiek
        krok rzuci wyjątkiem; wtedy ``_infer`` spada na ``session.run`` bez zmiany
        wyniku.
        """
        binding = self._thread_binding()
        if binding is None:
            return None
        try:
            binding.bind_cpu_input("input_ids", input_ids)
            binding.bind_cpu_input("attention_mask", attention_mask)
            if has_tti:
                binding.bind_cpu_input("token_type_ids", np.zeros_like(input_ids))
            binding.bind_output(self._output_name, device_type="cpu", device_id=0)
            session.run_with_iobinding(binding)
            # ORT >=1.20 zwraca None z run_with_iobinding przy bind_output — wyjścia
            # czytamy z samego bindingu (ten sam bufor, zero dodatkowego przebiegu).
            out_values = binding.get_outputs() or ()
            if not out_values:
                return None
            matrix = np.asarray(out_values[0].numpy(), dtype=np.float64)
            rows = matrix.shape[0] if matrix.ndim in (2, 3) else -1
            if rows != n_rows:
                raise ValueError(f"IOBinding zwrócił {rows} wierszy dla {n_rows} tekstów")
            return matrix
        except (RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
            # KAŻDY błąd IOBinding = spadek na session.run (wynik identyczny)
            log_event(
                "substrate.vector_index",
                "DEBUG",
                "IOBinding inference failed, falling back to session.run: %s",
                exc,
            )
            try:
                binding.clear_binding_inputs()
                binding.clear_binding_outputs()
            except Exception as clear_exc:  # pragma: no cover — spadek i tak wraca do session.run
                log_event(
                    "substrate.vector_index",
                    "DEBUG",
                    "IOBinding clear_binding failed after inference error: %s",
                    clear_exc,
                )
            return None

    # ------------------------------------------------------------------ infer
    def _infer(self, texts: list[str]) -> np.ndarray:
        """Surowy przebieg ONNX + pooling CLS + normalizacja L2 (bez post-hoc)."""
        self._initialize()
        for text in texts:
            if not isinstance(text, str):
                raise TypeError(f"OnnxDenseEncoder oczekuje str, dostał {type(text).__name__}")

        tokenizer = self._tokenizer
        session = self._session
        if tokenizer is None or session is None:  # pragma: no cover - _initialize gwarantuje stan
            raise EncoderUnavailableError("Sesja ONNX nie została zainicjalizowana")

        with self._lock:
            if len(texts) == 1:
                tokenizer.no_padding()
                enc = tokenizer.encode(texts[0], add_special_tokens=True)
                input_ids = np.asarray([enc.ids], dtype=np.int64)
                attention_mask = np.asarray([enc.attention_mask], dtype=np.int64)
            else:
                tokenizer.enable_padding(pad_id=self._pad_id, pad_token="[PAD]")
                encodings = tokenizer.encode_batch(texts, add_special_tokens=True)
                input_ids = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
                attention_mask = np.asarray([enc.attention_mask for enc in encodings], dtype=np.int64)

        feed: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask}
        has_tti = self._has_token_type_ids
        if has_tti is None:
            has_tti = any(getattr(inp, "name", "") == "token_type_ids" for inp in session.get_inputs())
            self._has_token_type_ids = bool(has_tti)
        if has_tti:
            feed["token_type_ids"] = np.zeros_like(input_ids)
        matrix = self._infer_iobinding(session, input_ids, attention_mask, bool(has_tti), len(texts))
        if matrix is None:
            outputs = session.run([self._output_name], feed)
            matrix = np.asarray(outputs[0], dtype=np.float64)
        if matrix.ndim == 3:  # graf bez poolingu - bierzemy token CLS
            matrix = matrix[:, 0, :]
        if matrix.shape[0] != len(texts):
            raise EncoderUnavailableError(
                f"Graf zwrócił {matrix.shape[0]} wektorów dla {len(texts)} tekstów"
            )
        if matrix.shape[1] != self._dimension:
            raise ValueError(
                f"Graf zwrócił wektor o wymiarze {matrix.shape[1]}, "
                f"a wykryty wymiar modelu to {self._dimension}"
            )

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, NORM_EPS)
        return matrix

    def _run(self, texts: list[str]) -> np.ndarray:
        """Znormalizowane osadzenia z opcjonalnym post-hoc centering (V88b/T7).

        Returns the canonical bus representation: a C-contiguous ``float32`` matrix.
        `.tolist()` belongs to serialization boundaries only, never to the hot path.
        """
        matrix = self._infer(texts)
        if self._centering_enabled and self._centering_mean is None:
            self._fit_centering_mean()
        if self._centering_mean is None:
            return np.ascontiguousarray(matrix, dtype=np.float32)
        if self._initialized and matrix.shape[1] != self._centering_mean.shape[0]:
            raise ValueError(
                f"Wymiar osadzenia ({matrix.shape[1]}) != wymiar średniej centrowania "
                f"({self._centering_mean.shape[0]})"
            )
        matrix = self._apply_post_hoc(matrix)
        return np.ascontiguousarray(matrix, dtype=np.float32)

    def encode(self, text: Any) -> np.ndarray:
        """Embedding dokumentu (bez prefiksu) — do zapisu w pamięci.

        Akceptuje pojedynczy ciąg znaków (zwraca ``np.ndarray[float32]``) lub sekwencję
        (zwraca ``np.ndarray[float32]`` o kształcie ``(n, dim)``).
        """
        if isinstance(text, str):
            digest = xxhash.xxh3_64_intdigest(text.encode("utf-8"))
            with self._lock:
                entry = self._encode_cache.get(digest)
                if entry is not None and entry[0] == text:
                    self._encode_cache.move_to_end(digest)
                    return entry[1].copy()
            vec = as_float32_vector(self._run([text])[0])
            with self._lock:
                self._encode_cache[digest] = (text, vec)
                self._encode_cache.move_to_end(digest)
                if len(self._encode_cache) > self._encode_cache_max:
                    self._encode_cache.popitem(last=False)
            return vec.copy()
        if isinstance(text, (list, tuple)):
            return as_float32_vector(self._run(list(text)))
        return as_float32_vector(self._run([str(text)])[0])

    def encode_query(self, text: str) -> np.ndarray:
        """Embedding zapytania retrieval (symetryczny z ``encode``).

        Klucz cache'u jest ZNORMALIZOWANY (trim + lowercase + collapse WS) — aliasy
        tego samego zapytania trafiają w jeden wpis zamiast w osobne missy; powtórzone
        równoległe missy czekają na jedno wniesienie (single-flight) zamiast powtarzać
        pełny inference (piki `span_onnx_q_ms` p95 ~391 ms).
        """
        norm = _normalize_query_text(text)
        key = _query_cache_key_from_norm(norm)
        with self._lock:
            cached_entry = self._query_cache.get(key)
            if cached_entry is not None and cached_entry[0] == norm:
                self._query_cache.move_to_end(key)
                return cached_entry[1].copy()
        owner_event: threading.Event | None = None
        with self._lock:
            cached_entry = self._query_cache.get(key)
            if cached_entry is not None and cached_entry[0] == norm:
                self._query_cache.move_to_end(key)
                return cached_entry[1].copy()
            inflight = self._inflight.get(key)
            if inflight is None:
                owner_event = inflight = threading.Event()
                self._inflight[key] = owner_event
        if owner_event is None:
            if inflight.wait(_QUERY_INFLIGHT_WAIT_S):
                cached_entry = self._query_cache.get(key)
                if cached_entry is not None and cached_entry[0] == norm:
                    return cached_entry[1].copy()
        try:
            vec = as_float32_vector(self._run([text])[0])
            with self._lock:
                self._query_cache[key] = (norm, vec)
                self._query_cache.move_to_end(key)
                while len(self._query_cache) > self._query_cache_max:
                    self._query_cache.popitem(last=False)
                self._encode_cache[key] = (text, vec.copy())
                self._encode_cache.move_to_end(key)
                while len(self._encode_cache) > self._encode_cache_max:
                    self._encode_cache.popitem(last=False)
        finally:
            if owner_event is not None:
                with self._lock:
                    self._inflight.pop(key, None)
                owner_event.set()
        return as_float32_vector(vec.copy())


    def encode_batch(self, texts: Sequence[str]) -> np.ndarray:
        """True batching: jeden przebieg sesji ONNX na partię tekstów."""
        if not texts:
            return np.zeros((0, int(self._dimension or 0)), dtype=np.float32)
        return as_float32_vector(self._run(list(texts)))



"""V230: Native C++ SIMD Vector Store (usearch HNSW + SQLite/RAM Me"""



UPSERT_KEY_PAYLOAD_FIELD = "upsert_key"
KV_UPSERT_PREFIX = "kv:"
_POINT_ID_MASK = (1 << 63) - 1

def normalize_upsert_key(k: str | None) -> str:
    if not k:
        return ""
    s = str(k).strip()
    return s[len(KV_UPSERT_PREFIX):].strip() if s.startswith(KV_UPSERT_PREFIX) else s
def _point_id_for_key(key: str) -> int:
    return xxhash.xxh3_64_intdigest(normalize_upsert_key(key).encode("utf-8")) & _POINT_ID_MASK

_VECTOR_WRITE_ALLOWED_FILES: tuple[str, ...] = (
    "write_path.py",
    "write_tx.py",
    "sleep_pipeline.py",
    "vector_index.py",
)


def _enforce_direct_vector_write_trap() -> None:
    """Fail-fast guard blocking direct vector writes bypassing EpistemicWritePath."""
    if os.environ.get("ATLAS_STRICT_WRITE_TRAP", "1") != "1":
        return
    cur_frame = inspect.currentframe()
    f = cur_frame.f_back if cur_frame else None
    caller_name = ""
    caller_file = ""
    allowed = False
    while f is not None:
        fn = f.f_code.co_filename
        if "vector_index.py" not in fn:
            if not caller_file:
                caller_file = fn
                caller_name = f.f_code.co_name
            if any(af in fn for af in _VECTOR_WRITE_ALLOWED_FILES):
                allowed = True
                break
        f = f.f_back
    if not allowed:
        raise InvariantViolation(
            module="l2_semantic.vector_store",
            name="direct_write_trap",
            observed=0,
            expected=1,
            hint=f"Direct write bypassed EpistemicWritePath: caller={caller_name} in {caller_file}",
        )


class USearchVectorStore:
    """L2: Produkcyjny Natywny Magazyn Wektorowy (C++ SIMD HNSW usearch + SQLite/RAM)."""

    @property
    def encoder_backend(self) -> str:
        """Deterministic backend identifier: 'onnx_real' or 'fallback_crc32_DEGRADED'."""
        if type(self.encoder).__name__ == "OnnxDenseEncoder":
            return "onnx_real"
        return "fallback_crc32_DEGRADED"

    def __init__(
        self,
        collection_name: str | None = None,
        location: str = ":memory:",
        dimension: int = 512,
        encoder: Any | None = None,
        owner: str = "vector_store",
        path: str | None = None,
    ):
        if path is not None:
            location = str(path)
        self.collection_name = collection_name or "hermes_episodic_memory_68m"
        self.location = location
        self.owner_label = owner
        self.dimension = dimension
        self._local_mode = False

        if encoder is not None:
            self.encoder = encoder
        elif dimension != 512:
            self.encoder = DeterministicFallbackEncoder(dimension=dimension)
        else:
            try:
                if missing_artifacts(resolve_model_dir()):
                    self.encoder = DeterministicFallbackEncoder(dimension=dimension)
                else:
                    self.encoder = get_shared_onnx_dense_encoder(dimension=dimension, lazy_init=True)
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                log_event("l2_semantic.vector_store", "DEBUG", "ONNX encoder unavailable; using fallback encoder: %s", exc)
                self.encoder = DeterministicFallbackEncoder(dimension=dimension)

        self._lock = asyncio.Lock()
        self._sync_lock = threading.RLock()
        self.index = Index(ndim=dimension, metric="cos", dtype="f32")
        self._payloads: dict[int, dict[str, Any]] = {}
        self._key_to_id: dict[str, int] = {}
        self._id_to_key: dict[int, str] = {}
        self._raw_vectors: dict[int, np.ndarray] = {}
        self._vectors_ram: dict[str, np.ndarray] = {}
        self._vectors_cache: dict[str, np.ndarray] = {}
        self._whitening_mu: np.ndarray | None = None
        self._whitening_top_k: np.ndarray | None = None
        self._dirty_inserts: int = 0
        # R2-3: LRU (OrderedDict) pod _sync_lock — ograniczony cache osadzeń, eviction
        # najdawniej użytego wpisu po przekroczeniu 2048 (popitem(last=False)).
        self._encode_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._encode_cache_max: int = 2048
        self.client: Any | None = None
        self.last_hybrid_stats: dict[str, Any] = {}

        self._is_memory = location == ":memory:"
        self._db_conn: sqlite3.Connection | None = None
        self.index_path: Path | None = None
        self._stored_encoder_backend: str | None = None

        if not self._is_memory:
            base_dir = Path(location).expanduser().resolve()
            base_dir.mkdir(parents=True, exist_ok=True)
            self.index_path = base_dir / "index.usearch"
            db_path = base_dir / "metadata.sqlite"
            self._db_conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._db_conn.execute("PRAGMA journal_mode=WAL")
            self._db_conn.execute("PRAGMA synchronous=NORMAL")
            self._db_conn.execute("PRAGMA busy_timeout=5000")
            self._db_conn.execute("PRAGMA temp_store=MEMORY")
            self._db_conn.execute("PRAGMA cache_size=-32000")
            self._db_conn.execute("CREATE TABLE IF NOT EXISTS vector_payloads (id INTEGER PRIMARY KEY, key TEXT UNIQUE, payload TEXT, vector BLOB)")
            self._db_conn.execute("CREATE TABLE IF NOT EXISTS index_meta (key TEXT PRIMARY KEY, value TEXT)")
            self._db_conn.commit()
            row_meta = self._db_conn.execute("SELECT value FROM index_meta WHERE key = 'encoder_backend'").fetchone()
            if row_meta and row_meta[0]:
                self._stored_encoder_backend = str(row_meta[0])
            elif self._active_encoder_backend() == "onnx_real" and self._db_conn.execute("SELECT 1 FROM vector_payloads LIMIT 1").fetchone():
                self._db_conn.execute("INSERT OR REPLACE INTO index_meta VALUES ('encoder_backend', 'onnx_real')")
                self._db_conn.commit()
                self._stored_encoder_backend = "onnx_real"
            payload_cnt_row = self._db_conn.execute("SELECT COUNT(*) FROM vector_payloads").fetchone()
            existing_vec_cnt = int(payload_cnt_row[0]) if payload_cnt_row else 0
            row_space = self._db_conn.execute("SELECT value FROM index_meta WHERE key = 'vector_space'").fetchone()
            stored_space = str(row_space[0]) if (row_space and row_space[0]) else ""
            if self._is_corpus_centering():
                if existing_vec_cnt == 0:
                    self._db_conn.execute("INSERT OR REPLACE INTO index_meta VALUES ('vector_space', 'isotropic')")
                    self._db_conn.commit()
                elif stored_space != "isotropic":
                    log_event(
                        "l2_semantic.vector_backend",
                        "WARNING",
                        "Backend %s: centrowanie izotropowe aktywne z pliku isotropic_center.npy — "
                        "istniejąca kolekcja %s (%d wektorów, vector_space=%s) wymaga re-embeddingu "
                        "wektorów zapisanych w przestrzeni RAW (V362-H admission space-consistency)",
                        self._active_encoder_backend(),
                        self.collection_name,
                        existing_vec_cnt,
                        stored_space or "unset",
                    )
            self._load_from_disk(base_dir)

    def _is_corpus_centering(self) -> bool:
        enc = self.encoder
        return bool(enc is not None and hasattr(enc, "corpus_centering") and enc.corpus_centering)

    def _persist_vector_space_meta(self) -> None:
        if self._db_conn is None:
            return
        space = "isotropic" if self._is_corpus_centering() else "raw"
        self._db_conn.execute("INSERT OR REPLACE INTO index_meta VALUES ('vector_space', ?)", (space,))

    def _active_encoder_backend(self) -> str:
        if type(self.encoder).__name__ == "OnnxDenseEncoder":
            return "onnx_real"
        return "fallback_crc32_DEGRADED"

    def _enforce_encoder_space_guard(self) -> None:
        """Prevents fallback_crc32 hashes from poisoning an existing onnx_real USearch index."""
        active_kind = self._active_encoder_backend()
        if self._db_conn is not None and self._stored_encoder_backend is None:
            row_meta = self._db_conn.execute("SELECT value FROM index_meta WHERE key = 'encoder_backend'").fetchone()
            if row_meta and row_meta[0]:
                self._stored_encoder_backend = str(row_meta[0])
        if self._stored_encoder_backend == "onnx_real" and active_kind != "onnx_real":
            raise RuntimeError(
                f"Vector Space Poison Guard: refusing to write '{active_kind}' vectors into "
                f"'onnx_real' USearch index at {self.index_path}. Run: pixi run bootstrap --repair"
            )
        if active_kind == "onnx_real" and self._db_conn is not None and self._stored_encoder_backend != "onnx_real":
            self._db_conn.execute("INSERT OR REPLACE INTO index_meta VALUES ('encoder_backend', 'onnx_real')")
            self._db_conn.commit()
            self._stored_encoder_backend = "onnx_real"

    def _recompute_whitening(self) -> None:
        if len(self._raw_vectors) < 8:
            return
        X = np.stack(list(self._raw_vectors.values()))
        self._whitening_mu = np.mean(X, axis=0, keepdims=True)
        Xc = X - self._whitening_mu
        _u, _s, Vt = np.linalg.svd(Xc, full_matrices=False)
        self._whitening_top_k = Vt[:min(3, Vt.shape[0])]

    def _whiten_vector(self, v: np.ndarray) -> np.ndarray:
        v_arr = np.asarray(v, dtype=np.float32)
        if self._whitening_mu is None or self._whitening_top_k is None:
            if v_arr.ndim == 1:
                n = float(np.dot(v_arr, v_arr))
                return v_arr * (1.0 / np.sqrt(n)) if n > 1e-24 else v_arr
            norm = np.linalg.norm(v_arr, axis=-1, keepdims=True)
            return v_arr / np.maximum(norm, 1e-12)
        return cpp23_vector_whiten(v_arr, self._whitening_mu, self._whitening_top_k)

    def _rebuild_whitened_index(self) -> None:
        self.index = Index(ndim=self.dimension, metric="cos", dtype="f32")
        for pid, raw_v in self._raw_vectors.items():
            w_v = self._whiten_vector(raw_v)
            self.index.add(pid, w_v)
            k = self._id_to_key.get(pid)
            if k:
                self._vectors_ram[k] = w_v
                self._vectors_ram[normalize_upsert_key(k)] = w_v


    def _load_from_disk(self, base_dir: Path) -> None:
        if self._db_conn is None or self.index_path is None:
            raise RuntimeError("Vector store DB connection or index_path not initialized")
        rows = self._db_conn.execute("SELECT id, key, payload, vector FROM vector_payloads").fetchall()
        for pid, key, pl_json, vec_bytes in rows:
            pl = native_json.loads(pl_json) if pl_json else {}
            self._payloads[pid] = pl
            self._key_to_id[key] = pid
            self._id_to_key[pid] = key
            if vec_bytes:
                vec_arr = np.frombuffer(vec_bytes, dtype=np.float32)
                if len(vec_arr) == self.dimension:
                    self._raw_vectors[pid] = vec_arr
                    if key:
                        self._vectors_cache[key] = vec_arr
                        self._vectors_cache[normalize_upsert_key(key)] = vec_arr
                        self._vectors_ram[key] = vec_arr
                        self._vectors_ram[normalize_upsert_key(key)] = vec_arr

        if len(self._raw_vectors) >= 8:
            self._recompute_whitening()
            self._rebuild_whitened_index()
            self._persist_index()
        elif self.index_path.exists() and self.index_path.stat().st_size > 0:
            try:
                self.index.load(str(self.index_path))
            except (OSError, RuntimeError) as exc:
                log_event("l2_semantic.vector_store", "WARNING", "Nieudany odczyt usearch: %s", exc)
        else:
            for pid, vec_arr in self._raw_vectors.items():
                if pid not in self.index:
                    self.index.add(pid, vec_arr)
            if self._raw_vectors:
                self._persist_index()

    def _persist_index(self) -> None:
        if self.index_path is not None:
            try:
                self.index.save(str(self.index_path))
                self._dirty_inserts = 0
            except (OSError, RuntimeError) as exc:
                log_event("l2_semantic.vector_store", "WARNING", "usearch index save failed: %s", exc)

    def flush_sync(self) -> None:
        with self._sync_lock:
            if self._db_conn is not None:
                try:
                    self._persist_vector_space_meta()
                    self._db_conn.commit()
                except (sqlite3.Error, OSError) as exc:
                    log_event("l2_semantic.vector_store", "DEBUG", "flush_sync sqlite commit note: %s", exc)
            if self._dirty_inserts > 0:
                self._persist_index()

    def close(self) -> None:
        with self._sync_lock:
            self.flush_sync()
            if self._db_conn is not None:
                try:
                    self._db_conn.close()
                except sqlite3.Error as exc:
                    log_event("l2_semantic.vector_store", "DEBUG", "vector_store db close note: %s", exc)
                self._db_conn = None

    def encode(self, text: Any) -> np.ndarray:
        if not hasattr(self.encoder, "encode"):
            return np.zeros(int(self.dimension), dtype=np.float32)
        return as_float32_vector(self.encoder.encode(text))

    def encode_batch(self, texts: Sequence[str]) -> Any:
        if not hasattr(self.encoder, "encode_batch"):
            return [self.encode(t) for t in texts]
        return as_float32_vector(self.encoder.encode_batch(texts))

    def _encode_text(self, text: str) -> np.ndarray:
        norm = normalize_stored_text(text)
        with self._sync_lock:
            cached = self._encode_cache.get(norm)
            if cached is not None:
                self._encode_cache.move_to_end(norm)
                return cached
        try:
            vec = as_float32_vector(self.encoder.encode(norm))
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Text encoding failed: {exc}") from exc
        with self._sync_lock:
            self._encode_cache[norm] = vec
            self._encode_cache.move_to_end(norm)
            if len(self._encode_cache) > self._encode_cache_max:
                self._encode_cache.popitem(last=False)
        return vec

    def _encode_query(self, text: str) -> np.ndarray:
        # Inferencja biegnie POZA `_sync_lock`: trzymanie go przez caly przebieg ONNX
        # (~391 ms p95 miss) serializowalo kazdy rownolegly odczyt i bylo zrodlem pikow
        # `span_onnx_q_ms`. Cache jest publikowany po powrocie (double-checked).
        norm = normalize_stored_text(text)
        with self._sync_lock:
            cached = self._encode_cache.get(norm)
            if cached is not None:
                self._encode_cache.move_to_end(norm)
                return cached
        encoder = self.encoder
        encode_fn: Any = getattr(encoder, "encode_query", None)
        try:
            vec = as_float32_vector(encode_fn(norm) if callable(encode_fn) else encoder.encode(norm))
        except (RuntimeError, ValueError) as exc:
            raise RuntimeError(f"Query encoding failed: {exc}") from exc
        with self._sync_lock:
            self._encode_cache[norm] = vec
            self._encode_cache.move_to_end(norm)
            if len(self._encode_cache) > self._encode_cache_max:
                self._encode_cache.popitem(last=False)
        return vec

    def _insert_internal(
        self,
        record: MemoryRecord,
        raw_text: str | None = None,
        *,
        upsert_key: str | None = None,
        defer_commit: bool = False,
    ) -> str:
        self._enforce_encoder_space_guard()
        text = raw_text or f"{record.effective_subject} {record.predicate} {record.object}"
        if record.vector is not None and len(record.vector) == self.dimension:
            vec = record.vector
        elif hasattr(self.encoder, "encode"):
            vec = self.encoder.encode(normalize_stored_text(text))
        else:
            vec = self._encode_text(text)
        vec_arr = np.asarray(vec, dtype=np.float32)
        canon_uk = normalize_upsert_key(upsert_key) if upsert_key is not None else None
        pid = _point_id_for_key(canon_uk) if canon_uk else ((int(time.time() * 1_000_000) ^ (zlib.crc32(text.encode("utf-8")) & 0x7FFFFFFF)) % 0x7FFFFFFF)

        meta_d = record.metadata or {}
        subj = record.effective_subject
        rec_payload = {
            "subject": record.subject,
            "predicate": record.predicate,
            "object": record.object,
            "value": record.value,
            "confidence": float(record.confidence),
            "timestamp": float(record.timestamp),
            "is_state_variable": bool(record.is_state_variable),
            "speech_act": getattr(record.speech_act, "value", str(record.speech_act)),
            "source_type": str(record.source_type),
            "importance_score": float(record.importance_score),
            "access_count": int(record.access_count),
            "last_accessed": float(record.last_accessed),
            "canonical_entity_id": record.canonical_entity_id,
            "metadata": dict(record.metadata or {}),
            "source_session_id": record.source_session_id,
            "falsifier": record.falsifier,
            "reach": record.reach,
            "derivation_envelope": record.derivation_envelope,
            EPISTEMIC_STATUS_FIELD: str(record.epistemic_status),
            "claim_source": record.claim_source,
            "raw_confidence": record.raw_confidence,
            "key": record.key,
        }
        payload = {
            "text": text,
            "record": rec_payload,
            "timestamp": float(record.timestamp), "confidence": float(record.confidence),
            "metadata": record.metadata, "upsert_key": canon_uk,
            "kv_key": canon_uk,
            "entity_root": str(subj).split(":")[0] if subj else (canon_uk.split(":")[0] if canon_uk else ""),
            "cpof_severity": float(meta_d.get("cpof_severity", meta_d.get("cpof", 0.0))),
            "reach": str(getattr(record, "reach", None) or meta_d.get("reach", "")),
            # V353-C1: prawda sesji = JAWNA sesja (metadata, pole rekordu albo
            # source_session_id), pierwszy nie-neutralny token wygrywa; neutralne
            # (hermes_default/"default") nigdy nie przykrywaja jawnej sesji rekordu.
            "session_id": next(
                (
                    c
                    for c in (
                        str(meta_d.get("session_id") or "").strip(),
                        str(getattr(record, "session_id", "") or "").strip(),
                        str(getattr(record, "source_session_id", "") or "").strip(),
                    )
                    if c and c not in ("default", HERMES_DEFAULT_SESSION, "global", "hermes_persistent", HERMES_GLOBAL_SESSION)
                ),
                HERMES_DEFAULT_SESSION,
            ),
        }
        stamp_epistemic_status(
            payload,
            record_epistemic_status(record),
            clear_superseded=True,
        )

        self._raw_vectors[pid] = vec_arr
        if len(self._raw_vectors) == 8 and self._whitening_mu is None:
            self._recompute_whitening()
            self._rebuild_whitened_index()
        w_vec = self._whiten_vector(vec_arr)
        if canon_uk:
            self._vectors_ram[canon_uk] = w_vec
            self._vectors_cache[canon_uk] = vec_arr
        uk = getattr(record, "upsert_key", None)
        if uk:
            self._vectors_ram[uk] = w_vec
            self._vectors_cache[uk] = vec_arr
        if pid in self.index:
            self.index.remove(pid)
        self.index.add(pid, w_vec)
        self._payloads[pid] = payload
        if canon_uk:
            self._key_to_id[canon_uk] = pid
            self._id_to_key[pid] = canon_uk

        if self._db_conn is not None:
            self._db_conn.execute("INSERT OR REPLACE INTO vector_payloads VALUES (?, ?, ?, ?)", (pid, canon_uk or str(pid), native_json.dumps(payload), vec_arr.tobytes()))
            self._dirty_inserts += 1
            if not defer_commit:
                self._persist_vector_space_meta()
                self._db_conn.commit()
                if self._dirty_inserts >= 10:
                    self._persist_index()
                    self._dirty_inserts = 0
        return str(pid)

    def insert_sync(self, record: MemoryRecord, raw_text: str | None = None, *, upsert_key: str | None = None) -> str:
        _enforce_direct_vector_write_trap()
        with self._sync_lock:
            return self._insert_internal(record=record, raw_text=raw_text, upsert_key=upsert_key)

    async def insert(self, record: MemoryRecord, raw_text: str | None = None, *, upsert_key: str | None = None) -> str:
        async with self._lock:
            return self.insert_sync(record, raw_text=raw_text, upsert_key=upsert_key)

    def upsert_sync(self, key: str, vector: Sequence[float] | np.ndarray, payload: dict[str, Any] | None = None) -> str:  # Boundary I/O: SQLite JSON payload upsert
        _enforce_direct_vector_write_trap()
        self._enforce_encoder_space_guard()
        norm = normalize_upsert_key(key)
        pid = _point_id_for_key(norm)
        vec_arr = np.asarray(vector, dtype=np.float32)
        pl = dict(payload or {})
        pl.setdefault("key", key)
        pl[UPSERT_KEY_PAYLOAD_FIELD] = norm
        pl["kv_key"] = norm

        with self._sync_lock:
            self._raw_vectors[pid] = vec_arr
            w_vec = self._whiten_vector(vec_arr)
            self._vectors_ram[norm] = w_vec
            self._vectors_ram[key] = w_vec
            self._vectors_cache[norm] = vec_arr
            self._vectors_cache[key] = vec_arr
            if pid in self.index:
                self.index.remove(pid)
            self.index.add(pid, w_vec)
            self._payloads[pid] = pl
            self._key_to_id[norm] = pid
            self._id_to_key[pid] = norm
            if self._db_conn is not None:
                self._db_conn.execute("INSERT OR REPLACE INTO vector_payloads VALUES (?, ?, ?, ?)", (pid, norm, native_json.dumps(pl), vec_arr.tobytes()))
                self._dirty_inserts += 1
                self._persist_vector_space_meta()
                if self._dirty_inserts % 10 == 0:
                    self._db_conn.commit()
                if self._dirty_inserts >= 50:
                    self._persist_index()
        return norm

    async def upsert(self, key: str, vector: Sequence[float] | np.ndarray, payload: dict[str, Any] | None = None) -> str:  # Boundary I/O: SQLite JSON payload upsert
        return self.upsert_sync(key=key, vector=vector, payload=payload)

    async def search(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.1,
        query_filter: Any | None = None,
        hybrid: bool = True,
        limit: int | None = None,
        query_vector: Sequence[float] | None = None,
        session_id: str | None = None,
        **kwargs: Any,
    ) -> list[VectorHit]:
        if limit is not None:
            top_k = limit
        if query_vector is not None and len(query_vector) == self.dimension:
            q_vec = np.asarray(query_vector, dtype=np.float32)
        else:
            norm_q = normalize_stored_text(query)
            with self._sync_lock:
                cached_q = self._encode_cache.get(norm_q)
                if cached_q is not None:
                    self._encode_cache.move_to_end(norm_q)
            if cached_q is not None:
                q_vec = np.asarray(cached_q, dtype=np.float32)
            elif hasattr(self.encoder, "encode_query"):
                raw_q = await asyncio.to_thread(self.encoder.encode_query, norm_q)
                q_vec = np.asarray(raw_q, dtype=np.float32)
            else:
                q_vec = np.asarray(await asyncio.to_thread(self._encode_query, query), dtype=np.float32)

        client_obj = self.client
        if client_obj is not None and hasattr(client_obj, "query_points"):
            flt = query_filter
            if flt is None:
                class _Cond:
                    def __init__(self, key: str, match: Any = None):
                        self.key = key
                        self.match = match
                class _Filter:
                    def __init__(self, must_not: Any = None):
                        self.must_not = must_not
                flt = _Filter(must_not=[_Cond(EPISTEMIC_STATUS_FIELD), _Cond(SUPERSEDED_FLAG_FIELD)])
            try:
                res = client_obj.query_points(
                    collection_name=self.collection_name,
                    query=as_float32_vector(q_vec),
                    query_filter=flt,
                    limit=top_k,
                    **kwargs,
                )
                if res and hasattr(res, "points"):
                    remote_hits: list[VectorHit] = []
                    for p in res.points:
                        pl_r = getattr(p, "payload", {}) or {}
                        pl_r = pl_r if hasattr(pl_r, "get") else {}
                        meta_r = dict(pl_r.get("metadata") or {})
                        kv_r = str(meta_r.get("kv_key") or pl_r.get("kv_key") or pl_r.get("upsert_key") or str(p.id))
                        remote_hits.append(
                            VectorHit(
                                id=str(p.id),
                                key=kv_r,
                                kv_key=kv_r,
                                upsert_key=str(pl_r.get("upsert_key") or kv_r),
                                text=str(pl_r.get("text") or ""),
                                score=float(getattr(p, "score", 1.0) or 0.0),
                                confidence=float(pl_r.get("confidence", 1.0) or 1.0),
                                timestamp=float(pl_r.get("timestamp", 0.0) or 0.0),
                                session_id=str(pl_r.get("session_id") or meta_r.get("session_id") or ""),
                                epistemic_status=record_epistemic_status(pl_r).value,
                                is_superseded=not is_record_active(pl_r, allow_reverification=True),
                                source_type=str(pl_r.get("source_type") or meta_r.get("source_type") or "user_explicit"),
                                metadata=meta_r,
                                via_dense=True,
                            )
                        )
                    return remote_hits
            except (RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
                log_event("l2_semantic.vector_store", "DEBUG", "Qdrant remote query fallback to local index: %s", exc)

        if len(self.index) == 0:
            return []

        with_vecs = bool(kwargs.get("with_vectors", False))
        if len(self.index) <= 10000:
            return self._execute_vector_search(q_vec, top_k, min_similarity, session_id, with_vecs)
        return await asyncio.to_thread(self._execute_vector_search, q_vec, top_k, min_similarity, session_id, with_vecs)

    def _execute_vector_search(
        self,
        q_vec: np.ndarray,
        top_k: int,
        min_similarity: float,
        session_id: str | None,
        with_vectors: bool,
    ) -> list[VectorHit]:
        with self._sync_lock:
            if len(self.index) == 0:
                return []
            fetch_count = min(max(top_k * 4, 30), len(self.index))
            if fetch_count <= 0:
                return []
            q_whitened = self._whiten_vector(q_vec)
            matches = self.index.search(q_whitened, fetch_count)
            # BUG-CAL28/V362-T4 (V362-G): skorygowane score w przestrzeni RAW, nie wybielonej.
            # Whitening (mu + top-3 PCA, _recompute_whitening) to akcelerator recallu dla ANN,
            # ale NIE przestrzeń scoringu: `1 - dist` w metryce cos na wektorach wybielonych
            # kompresuje podobieństwa w sposób zależny od statystyk korpusu (zmierzono: raw
            # cos 0.1242 -> wybielony 0.0589 dla tej samej pary query-doc po przekroczeniu
            # 8 wektorów). Wszystkie progi (min_similarity, MIN_VEC_* w candidates.py,
            # sigma2) są skalibrowane na RAW ONNX cos (b0f8cba: dyskryminacja 0.463 vs 0.06).
            # Score raportujemy więc kosinusem RAW (q_vec vs wektor pierwotny); geometry
            # whitened służy wyłącznie do wyszukiwania ANN.
            _whitening_active = self._whitening_mu is not None and self._whitening_top_k is not None
            q_raw_norm: np.ndarray | None = None
            if _whitening_active:
                _qn = np.linalg.norm(q_vec)
                q_raw_norm = (q_vec / _qn).astype(np.float32) if _qn > 1e-12 else None

            out: list[VectorHit] = []
            clean_sess = ""
            if session_id and session_id not in ("", "default", "global", HERMES_GLOBAL_SESSION, HERMES_DEFAULT_SESSION):
                clean_sess = session_id.replace("session_", "").strip()

            for pid, dist in zip(matches.keys, matches.distances, strict=False):
                sim = max(0.0, min(1.0, 1.0 - float(dist)))
                raw_vec = self._raw_vectors.get(int(pid))
                if _whitening_active and q_raw_norm is not None and raw_vec is not None:
                    _rv = np.asarray(raw_vec, dtype=np.float32)
                    _rvn = np.linalg.norm(_rv)
                    if _rvn > 1e-12:
                        _raw_sim = float(np.dot(q_raw_norm, _rv / _rvn))
                        sim = max(0.0, min(1.0, _raw_sim))
                if sim < min_similarity:
                    continue
                pl = self._payloads.get(int(pid))
                if pl is None:
                    continue
                rec = pl.get("record") or {}
                if not hasattr(rec, "get"):
                    rec = {}
                raw_meta = pl.get("metadata") or rec.get("metadata") or {}
                meta = dict(raw_meta) if hasattr(raw_meta, "items") else {}
                if not is_record_active(pl, allow_reverification=True) or not is_record_active(rec, allow_reverification=True):
                    continue
                pl_st = record_epistemic_status(pl)
                rec_st = record_epistemic_status(rec)
                ep_enum = rec_st if (pl_st is EpistemicStatus.ACTIVE and rec_st is not EpistemicStatus.ACTIVE) else pl_st
                ep_st = ep_enum.value
                is_sup = ep_enum is EpistemicStatus.SUPERSEDED
                rec_sess = str(
                    pl.get("session_id")
                    or meta.get("session_id")
                    or rec.get("session_id")
                    or ""
                ).replace("session_", "").strip()
                allowed_sess = (
                    (clean_sess, "global", "hermes_persistent", HERMES_GLOBAL_SESSION, HERMES_DEFAULT_SESSION, "default")
                    if clean_sess
                    else ("global", "hermes_persistent", HERMES_GLOBAL_SESSION, HERMES_DEFAULT_SESSION, "default")
                )
                if rec_sess and rec_sess not in allowed_sess:
                    continue
                if rec_sess and rec_sess not in ("default", HERMES_DEFAULT_SESSION, "global", "hermes_persistent", HERMES_GLOBAL_SESSION) and "session_id" not in meta:
                    meta["session_id"] = rec_sess
                kv_key = str(meta.get("kv_key") or pl.get("kv_key") or pl.get("upsert_key") or rec.get("subject") or "")
                upsert_key = str(pl.get("upsert_key") or kv_key or "")
                key = kv_key or upsert_key or str(pid)
                text = str(rec.get("object") or pl.get("text") or "")
                raw_st = rec.get("source_type") or meta.get("source_type") or pl.get("source_type") or "user_explicit"
                src_type = str(raw_st.value if hasattr(raw_st, "value") else raw_st)
                if "source_type" not in meta:
                    meta["source_type"] = src_type
                vec_tomb = bool(pl.get("vector_tombstone_pending") or meta.get("vector_tombstone_pending", False))
                raw_v = raw_vec if raw_vec is not None else self.index.get(int(pid))
                hit_vec = [float(x) for x in raw_v] if (with_vectors and raw_v is not None) else None
                out.append(
                    VectorHit(
                        id=str(pid),
                        key=key,
                        kv_key=kv_key,
                        upsert_key=upsert_key,
                        text=text,
                        score=float(sim),
                        confidence=float(pl.get("confidence", rec.get("confidence", 1.0)) or 1.0),
                        timestamp=float(pl.get("timestamp", rec.get("timestamp", 0.0)) or 0.0),
                        session_id=rec_sess,
                        epistemic_status=ep_st,
                        is_superseded=is_sup,
                        vector_tombstone_pending=vec_tomb,
                        source_type=src_type,
                        metadata=meta,
                        vector=hit_vec,
                        via_dense=True,
                    )
                )
            # Best-first po skalibrowanym (RAW) score — wcześniej kolejność = kolejność ANN
            # (whitened), co przy włączonym whiteningu nie jest już malejącym score.
            out.sort(key=lambda h: h.score, reverse=True)
            return out[:top_k]

    async def search_hybrid_async(
        self,
        query: str,
        limit: int = 10,
        session_id: str | None = None,
        query_filter: Any | None = None,
        query_vector: Sequence[float] | None = None,
        with_vectors: bool = True,
        **kwargs: Any,
    ) -> list[VectorHit]:
        hits = await self.search(
            query=query, top_k=limit, query_filter=query_filter, query_vector=query_vector, session_id=session_id, with_vectors=with_vectors, **kwargs
        )
        q_words = [w.lower().strip(".,!?:;\"'()[]{}") for w in query.split() if len(w.strip(".,!?:;\"'()[]{}")) >= 3]
        sparse_hits = 0
        for h in hits:
            txt = h.text.lower()
            if any(w in txt for w in q_words):
                h.via_sparse = True
                h.sparse_score = 0.5
                sparse_hits += 1
            else:
                h.via_sparse = False

        self.last_hybrid_stats = {
            "fused": len(hits), "sparse_branch_hits": sparse_hits,
            "dense_branch_hits": len(hits), "sparse_only": 0,
            "query_terms": len(q_words),
        }
        return hits

    def get_vectors_by_keys_sync(self, keys: list[str]) -> dict[str, np.ndarray]:
        if not keys:
            return {}
        with self._sync_lock:
            ram = self._vectors_ram
            cache = self._vectors_cache
            result: dict[str, np.ndarray] = {}
            for k in keys:
                vec = cache.get(k)
                if vec is None:
                    vec = ram.get(k)
                if vec is None:
                    canon = normalize_upsert_key(k)
                    vec = cache.get(canon)
                    if vec is None:
                        vec = ram.get(canon)
                    if vec is not None:
                        ram[k] = vec
                # V330-B (F-07/m7): wektor bez fizycznego punktu w indeksie nie jest "obecnym"
                # — RAM/cache bez członkostwa w index.size jest złudzeniem.
                if vec is not None and self._pid_indexed_sync(k):
                    result[k] = vec
            return result

    def get_vector_sync(self, key: str) -> np.ndarray | None:
        res = self.get_vectors_by_keys_sync([key])
        return res.get(key)

    def get_all_vectors_sync(self) -> list[np.ndarray]:
        with self._sync_lock:
            return [v for v in self._vectors_ram.values() if v is not None and getattr(v, "size", 0) > 0]

    def delete_by_upsert_key_sync(self, upsert_key: str | None) -> int:
        if not upsert_key:
            return 0
        canon = normalize_upsert_key(upsert_key)
        with self._sync_lock:
            pid = self._key_to_id.get(canon) or _point_id_for_key(canon)
            deleted = 1 if pid in self.index else 0
            if deleted:
                self.index.remove(pid)
            self._payloads.pop(pid, None)
            self._raw_vectors.pop(pid, None)
            self._key_to_id.pop(canon, None)
            if pid in self._id_to_key:
                old_k = self._id_to_key.pop(pid, None)
                if old_k:
                    self._vectors_cache.pop(old_k, None)
                    self._vectors_ram.pop(old_k, None)
            self._vectors_cache.pop(canon, None)
            self._vectors_cache.pop(upsert_key, None)
            self._vectors_ram.pop(canon, None)
            self._vectors_ram.pop(upsert_key, None)
            if self._db_conn is not None:
                self._db_conn.execute("DELETE FROM vector_payloads WHERE id = ? OR key = ?", (pid, canon))
                self._db_conn.commit()
                self._persist_index()
                self._dirty_inserts = 0
            return deleted

    async def delete_by_upsert_key(self, upsert_key: str | None) -> int:
        async with self._lock:
            return self.delete_by_upsert_key_sync(upsert_key)

    def delete_by_upsert_key_prefix_sync(self, prefix: str) -> int:
        pref = normalize_upsert_key(prefix)
        with self._sync_lock:
            return sum(self.delete_by_upsert_key_sync(k) for k in list(self._key_to_id.keys()) if k.startswith(pref))


    def delete_by_text_sync(self, text: str) -> int:
        with self._sync_lock:
            norm = text.strip()
            matches = [
                self._id_to_key.get(pid) or str(pid)
                for pid, pl in list(self._payloads.items())
                if str(pl.get("text", "")).strip() == norm
            ]
            return sum(self.delete_by_upsert_key_sync(key) for key in matches)

    def set_epistemic_status_sync(self, key: str, status: str) -> bool:
        """V349 (P3-2): propagate an epistemic status change into the vector channel.

        The recall filter drops hits whose payload reports ``suspended``/``superseded``,
        so without this the KV and vector channels drift and a sealed record keeps
        surfacing from ANN search. Returns True only when the key exists in the index.
        """
        norm = normalize_upsert_key(key)
        with self._sync_lock:
            pid = self._key_to_id.get(norm)
            if pid is None:
                return False
            pl = self._payloads.get(pid)
            if pl is None:
                return False
            status_enum = resolve_epistemic_status(status)
            stamp_epistemic_status(pl, status_enum)
            # Boundary parse: payload "record" is always a model_dump() mapping.
            rec_payload: dict[str, Any] = pl.get("record") or {}
            if rec_payload:
                stamp_epistemic_status(rec_payload, status_enum)
            vec = self._raw_vectors.get(pid)
            if self._db_conn is not None and vec is not None:
                try:
                    self._db_conn.execute(
                        "INSERT OR REPLACE INTO vector_payloads VALUES (?, ?, ?, ?)",
                        (pid, norm, native_json.dumps(pl), np.asarray(vec, dtype=np.float32).tobytes()),
                    )
                    self._db_conn.commit()
                except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
                    log_event(
                        "l2_semantic.vector_store",
                        "WARNING",
                        "V349 payload status persist failed for %s: %s",
                        key,
                        exc,
                    )
            return True

    def _pid_indexed_sync(self, key: str) -> bool:
        """V330-B (F-07/m6/m7): fizyczna obecność punktu w indeksie USearch (readback indeksu).

        Rejestr `_key_to_id`/RAM cache potrafi kłamać (połknięty Index.add, wycięty
        index.remove) — jedynym substratem jest sam `self.index`.
        """
        canon = normalize_upsert_key(key)
        pid = self._key_to_id.get(canon) or _point_id_for_key(canon)
        try:
            return bool(pid in self.index)
        except (RuntimeError, TypeError, ValueError) as exc:
            log_event("l2_semantic.vector_store", "WARNING", "F-07 index membership readback failed for %s: %s", key, exc)
            return False

    def contains_key_sync(self, key: str) -> bool:
        """V330-B (F-07/m6): klucz jest zaindeksowany WYŁĄCZNIE gdy jego punkt fizycznie
        istnieje w indeksie (Index.__contains__); rejestr bez indeksu nie jest dowodem."""
        with self._sync_lock:
            return self._pid_indexed_sync(key)

    def count_with_upsert_key_prefix_sync(self, prefix: str = KV_UPSERT_PREFIX) -> int:
        pref = normalize_upsert_key(prefix)
        with self._sync_lock:
            return sum(1 for k in self._key_to_id if k.startswith(pref) and self._pid_indexed_sync(k))


    def count_indexed_kv_points_sync(self) -> int:
        # V330-B (F-07/m7): liczymy punkty fizycznie obecne w indeksie, nie wpisy rejestru.
        with self._sync_lock:
            return sum(1 for k in self._key_to_id if self._pid_indexed_sync(k))

    def list_upsert_keys_sync(self, limit: int = 0) -> list[str]:
        """V330-B F-13: publiczny wgląd w zbiór zaindeksowanych upsert-key (audyt dywergencji)."""
        # V330-B (F-07/m7): rejestr widziany przez czytelnika = stan fizyczny indeksu.
        with self._sync_lock:
            keys = [k for k in self._key_to_id if self._pid_indexed_sync(k)]
        return keys[:limit] if limit and limit > 0 else keys

    def __len__(self) -> int:
        with self._sync_lock:
            return len(self.index)

    async def count(self) -> int:
        with self._sync_lock:
            return len(self.index)

    # API:reserved (V330-C S2 / F-11 uzasadnienie): point_id_for_upsert_key — mapowanie upsert_key->point_id: trwały kontrakt formatu indeksu wektorowego
    @staticmethod
    def point_id_for_upsert_key(upsert_key: str) -> int:
        return _point_id_for_key(upsert_key)


    @property
    def _records(self) -> list[dict[str, Any]]:
        with self._sync_lock:
            return list(self._payloads.values())


ENV_CONFIG_PATH = "ATLAS_VECTOR_CONFIG"
DEFAULT_CONFIG_PATH = resolve_atlas_data_root() / "vector_backend.json"

KIND_ONNX68 = "onnx68"
KIND_FASTEMBED = "fastembed"  # Wycofany

POST_HOC_NONE = ""
POST_HOC_CENTER = "center"
KNOWN_POST_HOC = (POST_HOC_NONE, POST_HOC_CENTER)
KNOWN_KINDS = (KIND_ONNX68,)

DEFAULT_COLLECTION = "hermes_episodic_memory_68m"
DEFAULT_DIMENSION = 512
ONNX68_DIMENSION = 512

@dataclass(frozen=True, slots=True)
class VectorBackend:
    """Opis aktywnego backendu wektorowego (serializowany do get_stats)."""

    kind: str = KIND_ONNX68
    collection: str = DEFAULT_COLLECTION
    dimension: int = DEFAULT_DIMENSION
    model_dir: str | None = None
    post_hoc: str = POST_HOC_NONE
    source: str = "defaults"

    def describe(self) -> dict:
        data = {
            "kind": self.kind,
            "collection": self.collection,
            "dimension": self.dimension,
            "model_dir": self.model_dir,
            "post_hoc": self.post_hoc,
            "source": self.source,
        }
        if self.kind == KIND_ONNX68:
            data["model_dir"] = str(resolve_model_dir(self.model_dir))
            missing = missing_artifacts(Path(data["model_dir"]))
            data["missing_artifacts"] = missing
        return data

def config_path(path: Path | str | None = None) -> Path:
    if path:
        return Path(path).expanduser()
    env_value = os.environ.get(ENV_CONFIG_PATH, "").strip()
    if env_value:
        return Path(env_value).expanduser()
    return DEFAULT_CONFIG_PATH

def load_vector_backend(path: Path | str | None = None) -> VectorBackend:
    """Czyta konfigurację backendu. Brak pliku ⇒ domyślny 512D PolDense-68M."""
    resolved = config_path(path)
    if not resolved.is_file():
        return VectorBackend()

    try:
        raw = native_json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Nieczytelny {resolved}: {exc}") from exc

    kind = str(raw.get("kind", "")).strip()
    if kind == KIND_FASTEMBED:
        raise ValueError(
            f"{resolved}: kind='fastembed' (384D) został trwale usunięty z ATLAS. "
            f"Dozwolone: {sorted(KNOWN_KINDS)} (512D PolDense-68M)."
        )
    if kind not in KNOWN_KINDS:
        raise ValueError(
            f"{resolved}: kind={kind!r} nieznany; dozwolone: {sorted(KNOWN_KINDS)} "
            "(celowo bez fallbacku — zły backend nie może po cichu udawać dobrego)"
        )

    backend = VectorBackend(
        kind=kind,
        collection=str(raw.get("collection") or DEFAULT_COLLECTION),
        dimension=int(raw.get("dimension") or ONNX68_DIMENSION),
        model_dir=raw.get("model_dir"),
        post_hoc=str(raw.get("post_hoc", POST_HOC_NONE)).strip(),
        source=str(resolved),
    )
    _validate(backend)
    return backend

def _validate(backend: VectorBackend) -> None:
    if backend.post_hoc not in KNOWN_POST_HOC:
        raise ValueError(
            f"post_hoc={backend.post_hoc!r} nieznany; dozwolone: {sorted(KNOWN_POST_HOC)} "
            "(celowo bez fallbacku — cicha zmiana przestrzeni osadzen zatruwa kolekcje)"
        )
    if backend.kind != KIND_ONNX68:
        return
    model_dir = resolve_model_dir(backend.model_dir)
    missing = missing_artifacts(model_dir)
    if missing:
        raise EncoderUnavailableError(
            f"Backend {KIND_ONNX68}: brak artefaktów w {model_dir}: {missing}. "
            "Brak enkodera to twardy błąd — nie ma przełączenia na inne modele."
        )
    hidden = _hidden_size(model_dir)
    if hidden is not None and hidden != backend.dimension:
        raise ValueError(
            f"Backend {KIND_ONNX68}: dimension={backend.dimension} w konfiguracji, "
            f"ale config.json modelu mówi hidden_size={hidden}. "
            "Zgodność wymiaru jest obowiązkowa (inaczej wektory trafiają do złej przestrzeni)."
        )

def _hidden_size(model_dir: Path) -> int | None:
    config_file = Path(model_dir) / "config.json"
    try:
        payload = native_json.loads(config_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = payload.get("hidden_size")
    return int(value) if isinstance(value, (int, float)) else None

_ENCODER_CACHE: dict[tuple[str, int, str, str, bool], Any] = {}

def build_encoder(backend: VectorBackend) -> Any:
    """Zwraca enkoder dla backendu (OnnxDenseEncoder dla PolDense-68M) z cache per-sygnatura."""
    if backend.kind == KIND_ONNX68:
        resolved_dir = resolve_model_dir(backend.model_dir)
        if missing_artifacts(resolved_dir):
            return DeterministicFallbackEncoder(dimension=backend.dimension)
        # V362-H (V362-H admission space-consistency, v355+v345): przestrzeń embedingu
        # retrievalu MUSI być ta sama, w której skalibrowano wszystkie progi downstream
        # (min_similarity, gate prior 0.5, sigma2; kalibracja b0f8cba: trafienie 0.463
        # vs szum 0.06 w przestrzeni izotropowej). WIP 0706acc: backend bez
        # vector_backend.json → post_hoc=NONE (default dataclassy) wyciszał centrowanie
        # isotropic_center.npy i odsłonił anizotropię RAW ONNX — zmierzone (probe7,
        # ten sam enkoder, ten sam tekst): OOD top1=0.7539/mean=0.6780 vs trafienie
        # 0.8087 (gap 0.055) → wszystko ponad bramkę 0.5 (v355 admission_rate=1.000,
        # v345 S05 ADMIT zamiast ABSTAIN). Z centrowaniem: OOD 0.3849 vs trafienie 0.4226.
        # Centering domyślnie aktywny, gdy istnieje plik kalibracyjny
        # isotropic_center.npy; post_hoc="center" wymusza go, post_hoc="" zapisany
        # jawnie w pliku konfiguracyjnym (source != "defaults") pozostaje wyłączeniem.
        _center_calibrated = (resolved_dir / "isotropic_center.npy").is_file()
        corpus_centering = (backend.post_hoc == POST_HOC_CENTER) or (
            _center_calibrated and backend.post_hoc == POST_HOC_NONE and backend.source == "defaults"
        )
        cache_key = (backend.kind, backend.dimension, str(resolved_dir), backend.post_hoc, bool(corpus_centering))
        if not missing_artifacts(resolved_dir) and cache_key in _ENCODER_CACHE:
            return _ENCODER_CACHE[cache_key]
        encoder = get_shared_onnx_dense_encoder(
            dimension=backend.dimension,
            model_dir=backend.model_dir,
            corpus_centering=corpus_centering,
        )
        encoder_dim = encoder.dimension
        if encoder_dim is not None and encoder_dim != backend.dimension:
            raise ValueError(
                f"Enkoder ONNX deklaruje {encoder_dim}D, konfiguracja {backend.dimension}D"
            )
        if backend.post_hoc == POST_HOC_CENTER:
            encoder.enable_corpus_centering()
            log_event("l2_semantic.vector_backend", "DEBUG",
                "Backend %s: post_hoc=center aktywny dla kolekcji %s",
                backend.kind, backend.collection,
            )
        elif corpus_centering:
            # V362-H: dokładna detekcja niezgodności RAW odbywa się przy otwarciu bazy w USearchVectorStore
            log_event("l2_semantic.vector_backend", "DEBUG",
                "Backend %s: centrowanie izotropowe aktywne z pliku isotropic_center.npy "
                "(post_hoc=unset, source=%s, collection=%s)",
                backend.kind, backend.source, backend.collection,
            )
        _ENCODER_CACHE[cache_key] = encoder
        return encoder
    raise ValueError(f"Nieobsługiwany kind={backend.kind!r}")


def resolve_encoder_backend(vector_store: Any) -> tuple[str, str]:
    """Returns `(encoder_backend, human_label)` without lying about ONNX fallback state."""
    enc = getattr(vector_store, "encoder", None) if vector_store is not None else None
    if enc is not None and type(enc).__name__ == "OnnxDenseEncoder" and getattr(enc, "is_initialized", False):
        return "onnx_real", "PolDense-68M Isotropic (ONNX)"
    return "fallback_crc32_DEGRADED", "FALLBACK_CRC32_DEGRADED (missing ~/.hermes/atlas/models/poldense68/)"



bind_encoder_provider(
    shared_onnx=get_shared_onnx_dense_encoder,
    build_encoder=build_encoder,
    load_vector_backend=load_vector_backend,
    fallback_cls=DeterministicFallbackEncoder,
)
