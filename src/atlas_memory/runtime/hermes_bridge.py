"""Ring 5 (runtime): Hermes Mnemosyne Bridge & Trajectory Extractor."""
from __future__ import annotations

import hashlib
import importlib
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import EpistemicStatus, RecallHit, resolve_epistemic_status
from atlas_memory.spec.models import (
    MISSING_CONFIDENCE_DEFAULT,
    EpistemicSource,
    MemoryRecord,
    TrustTier,
    first_non_none,
    resolve_score,
    resolve_veracity_confidence,
)
from atlas_memory.spec.paths import get_config, resolve_hermes_home
from atlas_memory.telemetry.logging_sink import log_event

"""V204 (Hermes Mnemosyne Storage Bridge): Clean decoupled bridge to BeamMemory (SQLite)."""




HERMES_DEFAULT_SESSION: str = "hermes:default"
_BEAM_MEMORY_CLS: Any | None = None


def _enforce_mnemosyne_offline_env() -> None:
    """Blocks hidden fastembed / HuggingFace downloads (e.g. BAAI/bge-small-en-v1.5) inside Mnemosyne."""
    os.environ["MNEMOSYNE_NO_EMBEDDINGS"] = "1"
    os.environ["MNEMOSYNE_SKIP_EMBEDDINGS"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"


def _get_beam_memory_cls() -> Any:
    """Lazily resolves mnemosyne.core.beam.BeamMemory on first bridge use."""
    global _BEAM_MEMORY_CLS
    _enforce_mnemosyne_offline_env()
    if _BEAM_MEMORY_CLS is None:
        try:
            mod = importlib.import_module("mnemosyne.core.beam")
            _BEAM_MEMORY_CLS = mod.BeamMemory
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("mnemosyne.core.beam.BeamMemory is not installed") from exc
    return _BEAM_MEMORY_CLS


def _resolve_hermes_home(explicit: str | None = None) -> str:
    """Rozwiązuje ścieżkę do katalogu domowego Hermes.

    R5-4: zero rekursywnego skanu `/opt` / `/home` — domykająca delegacja do
    kanonicznego `atlas_memory.spec.paths.resolve_hermes_home()` (param > env > ~/.hermes).
    """
    if explicit:
        return str(resolve_hermes_home(explicit))
    env_home = os.getenv("HERMES_HOME")
    if env_home:
        return str(resolve_hermes_home(env_home))
    try:
        cfg = get_config()
        if hasattr(cfg, "hermes_home") and cfg.hermes_home:
            return str(resolve_hermes_home(cfg.hermes_home))
    except (AttributeError, KeyError, RuntimeError, TypeError, OSError) as exc:
        log_event("hermes.mnemosyne_bridge", "DEBUG", "get_config().hermes_home lookup failed: %s", exc)
    return str(resolve_hermes_home())


_MNEMOSYNE_NOISE_MARKERS: tuple[str, ...] = (
    "[tool_call]", "[tool]", "===chunk", "<untrusted_tool_result", "## atlas memory context",
)


def _recall_hit_from_wire(raw: Any, *, session_id: str = "") -> RecallHit:
    """Wire/Beam boundary converter lifting external BeamMemory rows into ``RecallHit``."""
    if isinstance(raw, RecallHit):
        return raw
    if hasattr(raw, "get"):
        raw_conf = first_non_none(raw.get("confidence"), raw.get("veracity"))
        meta = dict(raw.get("metadata") or {}) if hasattr(raw.get("metadata"), "items") else {}
        if raw_conf is None:
            meta.setdefault("missing_confidence_provenance", True)
        return RecallHit(
            key=str(raw.get("key") or raw.get("subject") or ""),
            value=str(raw.get("content") or raw.get("value") or raw.get("object") or "").strip(),
            score=resolve_score(raw.get("score"), default=0.65),
            confidence=resolve_veracity_confidence(raw_conf, default=MISSING_CONFIDENCE_DEFAULT),
            source=str(raw.get("source") or ""),
            session_id=str(raw.get("session_id") or session_id),
            epistemic_status=resolve_epistemic_status(raw.get("epistemic_status"), default=EpistemicStatus.ACTIVE),
            metadata=meta,
        )
    return RecallHit(key="", value=str(raw or "").strip(), session_id=session_id)


def _filter_mnemosyne_noise(raw: list[Any] | tuple[Any, ...], *, session_id: str = "") -> tuple[RecallHit, ...]:
    """R5-4: usuwa szum narzędziowy ([TOOL_CALL]/[TOOL]/chunki) i podnosi wyniki BeamMemory na ``RecallHit``."""
    hits: list[RecallHit] = []
    for item in raw or ():
        hit = _recall_hit_from_wire(item, session_id=session_id)
        if not any(m in hit.value.lower() for m in _MNEMOSYNE_NOISE_MARKERS):
            hits.append(hit)
    return tuple(hits)


class MnemosyneStorageBridge:
    """Architektonicznie czysty most pamięci do rdzennego silnika BeamMemory (mnemosyne.core)."""

    def __init__(
        self,
        db_path: (str | Path) | None = None,
        hermes_home: str | None = None,
    ) -> None:
        home = _resolve_hermes_home(hermes_home)
        self._home: str = home
        self._db_path: Path = Path(db_path) if db_path else (Path(self._home) / "mnemosyne" / "data" / "mnemosyne.db")
        self._beams: dict[str, Any] = {}
        self._lock = threading.Lock()

    @property
    def _beam(self) -> Any:
        with self._lock:
            return self._beams.get(HERMES_DEFAULT_SESSION) or (next(iter(self._beams.values())) if self._beams else None)

    def get_beam(self, session_id: str = HERMES_DEFAULT_SESSION) -> Any:
        sid = session_id or HERMES_DEFAULT_SESSION
        with self._lock:
            if sid not in self._beams:
                beam_cls = _get_beam_memory_cls()
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
                self._beams[sid] = beam_cls(session_id=sid, db_path=self._db_path)
            return self._beams[sid]

    def initialize(self, session_id: str = HERMES_DEFAULT_SESSION, **kwargs: Any) -> None:
        home = kwargs.get("hermes_home")
        with self._lock:
            if home and home != self._home:
                self._home = home
                self._db_path = Path(home) / "mnemosyne" / "data" / "mnemosyne.db"
                self._beams.clear()
        self.get_beam(session_id or HERMES_DEFAULT_SESSION)

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        sid = session_id or HERMES_DEFAULT_SESSION
        beam = self.get_beam(sid)
        raw_roles = os.environ.get("MNEMOSYNE_SYNC_ROLES", "user,assistant,tool").lower()
        active_roles = {r.strip() for r in raw_roles.split(",") if r.strip()}

        if messages and isinstance(messages, list) and "tool" in active_roles:
            for msg in messages:
                if not msg:
                    continue
                role = msg.get("role")
                if role == "tool":
                    c = str(msg.get("content") or "").strip()
                    if c and len(c) > 5:
                        beam.remember(f"[TOOL] {c}", source="tool", importance=0.35)
                elif role == "assistant" and msg.get("tool_calls"):
                    for tc in msg.get("tool_calls") or []:
                        fn = (tc.get("function") or {}) if tc else {}
                        fname = fn.get("name", "")
                        fargs = fn.get("arguments", "")
                        if fname:
                            beam.remember(f"[TOOL_CALL] {fname}({fargs})", source="tool", importance=0.30)

        if "assistant" in active_roles and assistant_content and assistant_content.strip() and len(assistant_content.strip()) > 10:
            beam.remember(f"[ASSISTANT] {assistant_content.strip()}", source="conversation", importance=0.25)

        if "user" in active_roles and user_content and user_content.strip() and len(user_content.strip()) > 5:
            beam.remember(f"[USER] {user_content.strip()}", source="conversation", importance=0.50)

    def recall_records(
        self,
        query: str,
        *,
        session_id: str = "",
        top_k: int = 10,
    ) -> tuple[RecallHit, ...]:
        sid = session_id or HERMES_DEFAULT_SESSION
        beam = self.get_beam(sid)
        raw = beam.recall(query, top_k=top_k) or []
        return _filter_mnemosyne_noise(raw, session_id=sid)

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        sid = session_id or HERMES_DEFAULT_SESSION
        beam = self.get_beam(sid)
        # R5-4: prefetch filtruje szum narzędziowy dokładnie tak jak recall_records().
        hits = _filter_mnemosyne_noise(beam.recall(query, top_k=10), session_id=sid)
        if not hits:
            return ""
        return beam.format_context([h.to_wire() for h in hits])

    def shutdown(self) -> None:
        with self._lock:
            beams = list(self._beams.values())
            self._beams.clear()
        for beam in beams:
            close_fn = getattr(beam, "close", None)
            if not callable(close_fn):
                continue
            try:
                close_fn()
            except (OSError, ValueError, TypeError, RuntimeError, sqlite3.Error) as exc:
                log_event("hermes.mnemosyne_bridge", "DEBUG", "BeamMemory close failed: %s", exc)


_enforce_mnemosyne_offline_env()
try:
    import mnemosyne.core.beam  # noqa: F401
    from mnemosyne_hermes import MnemosyneMemoryProvider  # noqa: F401

    MNEMOSYNE_DELEGATE = MnemosyneStorageBridge
except ImportError as _mnemosyne_import_error:
    MNEMOSYNE_DELEGATE = None
    log_event(
        "hermes.atlas_provider",
        "WARNING",
        "mnemosyne_hermes NIEDOSTĘPNY w tym interpreterze (%s).",
        _mnemosyne_import_error,
    )


def _build_mnemosyne_delegate(delegate_cls: Any) -> Any:
    if delegate_cls is None:
        return None
    try:
        if issubclass(delegate_cls, MnemosyneStorageBridge):
            return delegate_cls()
    except TypeError as exc:
        log_event("hermes.mnemosyne_bridge", "DEBUG", "delegate_cls type check skipped: %s", exc)

    home = _resolve_hermes_home()
    instance = delegate_cls.__new__(delegate_cls)
    instance.__dict__["_init_home"] = home
    try:
        instance.__init__()
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("hermes.atlas_provider", "WARNING", "Mnemosyne delegate __init__ raised: %s", exc)

    if home:
        key = home
        bindings = instance.__dict__.setdefault("_bindings", {})
        if key not in bindings:
            bindings[key] = {
                "beam": None,
                "agent_identity": "",
                "session_id": "hermes_default",
            }
        instance.__dict__["_ambient_key"] = key
    return instance


_MNEMOSYNE_LINE_RE = re.compile(
    r"^\s*\[(?P<ts>[^\]]+)\]\s*"
    r"\(importance\s+(?P<imp>[\d.]+),\s*source\s+(?P<src>[^)]*)\)\s*"
    r"(?:\[(?P<trust>[^\]]*)\])?\s*"
    r"(?P<content>.*)$"
)


def _parse_iso_timestamp(ts: str) -> float:
    if not ts:
        return time.time()
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.timestamp()
    except ValueError, TypeError:
        return time.time()


def _trust_to_source(trust: str | None, source: str | None = None) -> EpistemicSource:
    return TrustTier.classify(trust, source).to_epistemic_source()


def _parse_mnemosyne_context(raw: str, fallback_query: str = "") -> list[Any]:
    if not raw or not raw.strip():
        return []

    records: list[MemoryRecord] = []
    for line in raw.splitlines():
        clean_l = line.strip()
        if not clean_l or clean_l.startswith("#"):
            continue

        m = _MNEMOSYNE_LINE_RE.match(clean_l)
        if not m:
            continue

        content_text = m.group("content").strip()
        try:
            importance = float(m.group("imp"))
        except ValueError, TypeError:
            importance = 0.5

        src_tag = (m.group("src") or "").strip()
        subj = f"mnemosyne:{src_tag}" if src_tag else "mnemosyne:context"
        records.append(
            MemoryRecord(
                subject=subj,
                predicate="context",
                object=content_text if content_text else clean_l,
                source_type=_trust_to_source(m.group("trust"), src_tag),
                importance_score=importance,
                metadata={
                    "importance": importance,
                    "source": src_tag,
                    "timestamp": m.group("ts"),
                    "trust": (m.group("trust") or "").strip(),
                },
                timestamp=_parse_iso_timestamp(m.group("ts")),
            )
        )

    if records:
        return records

    return [
        MemoryRecord(
            subject=fallback_query or "mnemosyne_context",
            predicate="context",
            object=raw.strip(),
            source_type=EpistemicSource.EXTERNAL_DOC,
            timestamp=time.time(),
        )
    ]


def _beam_dict_to_record(item: dict[str, Any], fallback_query: str = "") -> MemoryRecord:
    return MemoryRecord.from_beam_row(item, fallback_query=fallback_query)


def supplement_prefetch_from_mnemosyne(
    provider: Any,
    query: str,
    session_id: str,
    uds_res: dict[str, Any] | None,
    render_fn: Any,
) -> str | None:
    """V285: Hybrid Mnemosyne supplement when AtlasDaemon returns SKIP or <2 records on domain queries."""
    mnemo = getattr(provider, "_mnemosyne", None)
    if mnemo is None or not hasattr(mnemo, "recall_records"):
        return None
    reason = str((uds_res or {}).get("reason") or "")
    if reason in (
        "casual_greeting", "continuation_prompt", "empty_query",
        "system_notification", "low_lemma_coverage", "zero_lemma_skip",
    ):
        return None
    try:
        provider._ensure_mnemosyne_initialized(session_id)
        raw_hits = mnemo.recall_records(query, session_id=session_id, top_k=4)
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as exc:
        log_event("hermes.mnemosyne_bridge", "DEBUG", "mnemo.recall_records fallback: %s", exc)
        return None
    if not raw_hits:
        return None
    _meta_stop = {
        "pełny", "cały", "przeczytać", "czytać", "móc", "możesz", "zrobić",
        "plik", "read_file", "offset", "limit", "skil", "skill", "read",
        "omitted", "middle", "file", "czy",
    }
    q_words = {w.lower() for w in re.findall(r"\w+", query) if len(w) >= 4 and not w.isdigit()} - _meta_stop
    if not q_words:
        return None
    valid_hits: list[RecallHit] = []
    for raw_item in raw_hits:
        hit = _recall_hit_from_wire(raw_item, session_id=session_id) if not isinstance(raw_item, RecallHit) else raw_item
        content = hit.value.strip()
        if len(content) < 40 or content.startswith(("[TOOL_CALL]", "[TOOL]", "<untrusted", "[The user sent an image")):
            continue
        c_words = {w.lower() for w in re.findall(r"\w+", content) if len(w) >= 4} - _meta_stop
        if len(q_words & c_words) < 2:
            continue
        clean_c = re.sub(r"^\s*\[(?:USER|ASSISTANT|SYSTEM)\]:?\s*", "", content, flags=re.I).strip()
        subj = str(hit.key or "")
        if not subj:
            subj = f"mnemosyne:sup:{hashlib.sha256(clean_c.encode('utf-8')).hexdigest()[:12]}"
        elif ":" not in subj:
            subj = f"mnemosyne:wm:{subj}"
        try:
            valid_hits.append(
                RecallHit(
                    key=subj,
                    value=clean_c[:900],
                    confidence=resolve_veracity_confidence(hit.confidence, default=MISSING_CONFIDENCE_DEFAULT),
                    score=resolve_score(hit.score, default=0.65),
                    source=hit.source or "mnemosyne_bridge",
                    session_id=session_id or hit.session_id,
                    epistemic_status=hit.epistemic_status,
                    metadata=dict(hit.metadata),
                )
            )
        except (ValueError, TypeError) as exc:
            log_event("runtime.hermes_bridge", "WARNING", "Skipping invalid mnemosyne supplement item %r: %s", subj, exc)
            continue
    if not valid_hits:
        return None
    worker = getattr(provider, "_worker", None)
    if worker is not None and hasattr(worker, "submit"):
        for r in valid_hits[:2]:
            worker.submit(
                lambda rec=r: provider._call_uds_sync(
                    "remember",
                    {
                        "key": rec.key, "value": rec.value, "confidence": rec.confidence,
                        # R5-4: session_id jedzie razem z faktem (zero wycieku do przestrzeni globalnej).
                        "session_id": session_id,
                        "source_type": "mnemosyne_ingest",
                        "metadata": {"claim_source": "mnemosyne_bridge"},
                    },
                )
            )
    existing = list((uds_res or {}).get("records") or [])
    supplement_wire = [
        {**h.to_wire(), "channels": ["kv"]}
        for h in valid_hits[: max(1, 3 - len(existing))]
    ]
    # R5-4: fakty uzupełniające wchodzą do domkniętej pętli task_feedback na końcu sesji.
    recorder = getattr(provider, "_record_injected_facts", None)
    if callable(recorder):
        recorder(supplement_wire)
    return render_fn(existing + supplement_wire, max_object_chars=1200)







@dataclass(slots=True)
class ToolExecutionResult:
    """Typowana koperta wyniku wykonania narzędzia (V155 Filar II / SOTA 2027)."""

    tool_name: str
    output: str
    exit_code: int | None = None
    is_error: bool | None = None
    timed_out: bool = False
    error_message: str | None = None

    @classmethod
    def from_raw(
        cls,
        text: str,
        tool_name: str = "",
        parameters: dict[str, Any] | None = None,
        raw_tool_msg: dict[str, Any] | None = None,
    ) -> ToolExecutionResult:
        params = parameters or {}
        raw_msg = raw_tool_msg or {}
        output_str = text or ""

        # 1. Jawna flaga is_error w protokole narzędzi
        is_err: bool | None = None
        if "is_error" in raw_msg:
            is_err = bool(raw_msg["is_error"])

        # 2. Kod wyjścia (exit code) wyłącznie z metadanych protokołu / parametrów
        exit_c: int | None = None
        if "exit_code" in raw_msg:
            try:
                exit_c = int(raw_msg["exit_code"])
            except (ValueError, TypeError) as exc:
                log_event("hermes.trajectory_extractor", "DEBUG",
                          "[SWALLOW:exit-code-raw-parse-failed] %r", exc,
                          fields={"subsystem": "hermes.trajectory_extractor", "tool_name": tool_name,
                                  "error_type": type(exc).__name__, "error_repr": repr(exc)[:200],
                                  "swallow_decision": "fail_closed_none"})
        elif "exit_code" in params:
            try:
                exit_c = int(params["exit_code"])
            except (ValueError, TypeError) as exc:
                log_event("hermes.trajectory_extractor", "DEBUG",
                          "[SWALLOW:exit-code-params-parse-failed] %r", exc,
                          fields={"subsystem": "hermes.trajectory_extractor", "tool_name": tool_name,
                                  "error_type": type(exc).__name__, "error_repr": repr(exc)[:200],
                                  "swallow_decision": "fail_closed_none"})

        # 3. Timeout wyłącznie z metadanych protokołu / parametrów
        is_timeout = bool(raw_msg.get("timed_out") or raw_msg.get("timeout") or params.get("timed_out"))

        # 4. JSON payload inspection na poziomie ustrukturyzowanego schematu (a nie luźnego string match)
        err_msg: str | None = None
        stripped = output_str.strip()
        if stripped.startswith("{"):
            try:
                obj = native_json.loads(stripped)
                if isinstance(obj, dict):
                    if exit_c is None:
                        if "exit_code" in obj:
                            try:
                                exit_c = int(obj["exit_code"])
                            except (ValueError, TypeError):
                                exit_c = None
                        elif "returncode" in obj:
                            try:
                                exit_c = int(obj["returncode"])
                            except (ValueError, TypeError):
                                exit_c = None

                    if not is_timeout and bool(obj.get("timed_out")):
                        is_timeout = True

                    if obj.get("error"):
                        err_msg = str(obj["error"])
                        if is_err is None:
                            is_err = True
                    elif str(obj.get("status", "")).lower() in {"error", "failed", "failure"}:
                        err_msg = str(obj.get("message") or obj.get("error") or obj.get("status"))
                        if is_err is None:
                            is_err = True
                    elif str(obj.get("status", "")).lower() in {"ok", "success"}:
                        if is_err is None:
                            is_err = False
            except ValueError as exc:
                log_event("hermes.trajectory_extractor", "DEBUG",
                          "[SWALLOW:payload-json-parse-failed] %r", exc,
                          fields={"subsystem": "hermes.trajectory_extractor", "tool_name": tool_name,
                                  "error_type": type(exc).__name__, "error_repr": repr(exc)[:200],
                                  "swallow_decision": "hot_path_general_fallback"})

        return cls(
            tool_name=tool_name,
            output=output_str,
            exit_code=exit_c,
            is_error=is_err,
            timed_out=is_timeout,
            error_message=err_msg,
        )

def _content_to_text(content: Any) -> str:
    """Spłaszcza treść wyniku narzędzia do tekstu (str | list[{type:text,text}] | dict)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if hasattr(part, "get"):
                txt = part.get("text") or part.get("content") or ""
                parts.append(str(txt))
            else:
                parts.append(str(part))
        return "\n".join(parts)
    if hasattr(content, "items"):
        return native_json.dumps_str(content, default=str, ensure_ascii=False)
    return str(content)

def _parse_arguments(raw: Any) -> dict[str, Any]:
    """Argumenty tool_call bywają JSON-stringiem albo dictem — zwracaj dict, {} przy błędzie."""
    if hasattr(raw, "items"):
        return raw
    if isinstance(raw, str):
        try:
            parsed = native_json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"_raw": parsed}
        except ValueError:
            return {"_raw": raw}
    return {}

def _judge_result(
    result_or_text: ToolExecutionResult | str,
    tool_name: str = "",
    parameters: dict[str, Any] | None = None,
    raw_tool_msg: dict[str, Any] | None = None,
) -> tuple[bool, str | None]:
    """Weryfikacja sukcesu narzędzia w standardzie typowanej koperty (V155 Filar II).

    1. Sukces weryfikowany jest wyłącznie na podstawie flag protokołu (is_error) oraz kodu wyjścia (exit_code == 0).
    2. Obecność tokenów 'error' lub 'traceback' w treści komend inspekcyjnych o kodzie wyjścia 0 traktowana jest jako SUKCES.
    """
    if isinstance(result_or_text, ToolExecutionResult):
        envelope = result_or_text
    else:
        envelope = ToolExecutionResult.from_raw(
            text=result_or_text,
            tool_name=tool_name,
            parameters=parameters,
            raw_tool_msg=raw_tool_msg,
        )

    # 1. Kod wyjścia (exit code) procesu OS ma bezwzględny priorytet deterministyczny
    if envelope.exit_code is not None:
        if envelope.exit_code == 0:
            # Sukces bezwzględny — obecność słów "error", "fail", "traceback" w output traktowana jako dane
            return True, None
        return False, f"exit_code={envelope.exit_code}"

    # 2. Timeout z metadanych protokołu / parametrów
    if envelope.timed_out:
        return False, "timed_out"

    # 3. Jawna flaga błędu w protokole narzędzi
    if envelope.is_error is True:
        return False, envelope.error_message or envelope.output.strip() or "tool_flagged_error"

    # 4. Pusty wynik
    if not envelope.output or not envelope.output.strip():
        if envelope.is_error is False:
            return True, None
        return False, "no_result"

    # 5. Domyślnie sukces w przypadku braku sygnałów awarii
    return True, None

def extract_trajectory(
    messages: list[dict[str, Any]] | None, session_id: str
) -> list[dict[str, Any]]:
    """Wyciąga REALNĄ sekwencję wywołań narzędzi z transcriptu sesji.

    Zwraca [] gdy brak wywołań narzędzi. Każdy krok:
    {"tool_name", "action", "tool", "parameters", "success", "error", "session_id"}
    Sekwencja jest kolejnością appearances tool_calls w historii (chronologicznie).
    """
    if not messages or not isinstance(messages, list):
        return []

    # Indeks wyników narzędzi po tool_call_id (fallback: kolejność).
    results_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    ordered_results: list[tuple[str, dict[str, Any]]] = []
    for msg in messages:
        if not msg:
            continue
        if msg.get("role") == "tool":
            text = _content_to_text(msg.get("content"))
            call_id = msg.get("tool_call_id")
            if call_id:
                results_by_id[str(call_id)] = (text, msg)
            ordered_results.append((text, msg))

    steps: list[dict[str, Any]] = []
    pending_no_id = 0
    for msg in messages:
        if not msg or msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls") or []
        if not isinstance(tool_calls, list):
            continue
        for call in tool_calls:
            if not call:
                continue
            fn = call.get("function") or {}
            if not fn:
                continue
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            call_id = str(call.get("id") or "").strip()
            if call_id:
                # Ścisłe dopasowanie po call_id — brak wyniku NIE może kraść wyniku innego wywołania (V83)
                result_text, raw_tool_msg = results_by_id.get(call_id, ("", {}))
            else:
                if pending_no_id < len(ordered_results):
                    result_text, raw_tool_msg = ordered_results[pending_no_id]
                else:
                    result_text, raw_tool_msg = "", {}
                pending_no_id += 1

            params = _parse_arguments(fn.get("arguments"))
            success, error = _judge_result(
                result_text,
                tool_name=name,
                parameters=params,
                raw_tool_msg=raw_tool_msg,
            )
            steps.append(
                {
                    "tool_name": name,
                    "action": name,
                    "tool": name,
                    "parameters": params,
                    "success": success,
                    "error": error,
                    "session_id": session_id,
                }
            )
    return steps
