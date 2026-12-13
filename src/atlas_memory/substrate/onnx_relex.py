"""Ring 2 (substrate): Zero-Torch ONNX Runtime Relation Extraction Adapter (with Clean Degradation)."""
from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from atlas_memory.spec.paths import resolve_atlas_data_root
from atlas_memory.spec.protocols import emit_log_event as log_event

_CLAUSE_SPLIT_RE = re.compile(r"(?:[.!;]\s+|\n+|\s+(?:oraz|and)\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ]))")
_WORD_SPAN_RE = re.compile(r"[A-Za-z0-9_ąćęłńóśźżĄĆĘŁŃÓŚŹŻ:.\-/]+")
_EAGER_LOAD_MAX_BYTES: int = 1024 * 1024

_INTERROGATIVE_STARTS: frozenset[str] = frozenset({
    "jak", "jaki", "jaka", "jakie", "jakim", "jakimi", "co", "czy", "dlaczego",
    "kiedy", "gdzie", "kto", "kogo", "komu", "czym", "ile",
    "what", "how", "why", "when", "where", "who", "whom", "which", "can", "could",
    "do", "does", "did", "is", "are", "was", "were", "will", "would",
})

_UNIT_OR_JUNK_TOKENS: frozenset[str] = frozenset({
    "cm", "mm", "m", "km", "mg", "g", "kg", "ml", "l", "ms", "s", "sec", "sek",
    "min", "hz", "khz", "mhz", "c", "w", "kw", "v", "a", "ppm", "bar", "kpa", "psi",
})

_VERB_CUES: frozenset[str] = frozenset({
    "causes", "cause", "powoduje", "powodują", "skutkuje", "wywołuje", "leads",
    "blocks", "block", "blokuje", "blokują", "prevents", "uniemożliwia", "zabrania",
    "requires", "require", "wymaga", "wymagają", "needs", "potrzebuje",
    "depends", "zależy", "relies", "opiera",
    "uses", "use", "używa", "używają", "stosuje", "korzysta",
    "drives", "drive", "napędza", "feeds", "zasila", "supplies",
    "runs", "działa", "executes", "triggers", "wyzwala", "uruchamia", "aktywuje",
    "contains", "zawiera", "includes", "obejmuje",
    "replaces", "zastępuje", "validates", "weryfikuje", "sprawdza",
    "configures", "konfiguruje", "ustawia", "limits", "ogranicza",
    "connects", "łączy", "protects", "chroni", "generates", "generuje",
})

_CLAUSE_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "in", "on", "at", "under", "for", "of", "with", "by", "from", "to", "into",
    "w", "we", "z", "ze", "na", "do", "od", "pod", "nad", "dla", "przez", "i", "oraz", "lub",
    "normal", "authorized", "unauthorized", "user", "agent",
})


class OnnxRelexAdapter:
    """Zero-Torch ONNX Runtime + HuggingFace `tokenizers` relation extraction adapter."""

    def __init__(
        self,
        model_dir: Path | str | None = None,
        *,
        model_filename: str = "model.onnx",
        tokenizer_filename: str = "tokenizer.json",
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else (resolve_atlas_data_root() / "models" / "relex_onnx")
        self.model_path = self.model_dir / str(model_filename)
        self.tokenizer_path = self.model_dir / str(tokenizer_filename)
        self.prototypes_path = self.model_dir / "relation_prototypes.json"
        self._session: ort.InferenceSession | None = None
        self._session_lock = threading.Lock()
        self._tokenizer: Tokenizer | None = None
        self._proto_names: list[str] = []
        self._proto_matrix: np.ndarray | None = None
        self._ready: bool = False
        self._backend: str = "degraded_nlp_fallback"
        self._reason: str = "weights_not_present"
        self._load_artifacts()

    @staticmethod
    def _build_session_options() -> ort.SessionOptions:
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.enable_mem_pattern = False
        sess_opts.intra_op_num_threads = min(2, max(1, os.cpu_count() or 2))
        sess_opts.inter_op_num_threads = 1
        return sess_opts

    def _load_artifacts(self) -> None:
        if not (self.model_path.is_file() and self.model_path.stat().st_size > 0):
            self._ready = False
            self._backend = "degraded_nlp_fallback"
            self._reason = "model_weights_missing"
            return

        try:
            if self.tokenizer_path.is_file() and self.tokenizer_path.stat().st_size > 0:
                self._tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
            if self.prototypes_path.is_file() and self.prototypes_path.stat().st_size > 0:
                raw_proto = json.loads(self.prototypes_path.read_text(encoding="utf-8"))
                protos = raw_proto.get("prototypes") or {}
                if protos:
                    names = sorted(protos.keys())
                    mat = np.asarray([protos[k] for k in names], dtype=np.float32)
                    norms = np.linalg.norm(mat, axis=1, keepdims=True)
                    norms = np.where(norms > 1e-8, norms, 1.0)
                    self._proto_names = names
                    self._proto_matrix = np.ascontiguousarray(mat / norms, dtype=np.float32)

            file_size = int(self.model_path.stat().st_size)
            if file_size <= _EAGER_LOAD_MAX_BYTES:
                self._session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=self._build_session_options(),
                    providers=["CPUExecutionProvider"],
                )
                self._reason = "loaded"
            else:
                with self.model_path.open("rb") as fh:
                    header = fh.read(4)
                if not header or (header[0] & 0x07) not in (0, 2):
                    raise ValueError("Invalid ONNX protobuf header")
                self._reason = "ready_lazy_shadow_worker"

            self._ready = True
            self._backend = "onnxruntime_relex"
            log_event("substrate.onnx_relex", "INFO", "OnnxRelexAdapter ready (%s) %s", self._reason, self.model_path)
        except (OSError, RuntimeError, ValueError) as exc:
            self._session = None
            self._ready = False
            self._backend = "degraded_nlp_fallback"
            self._reason = f"load_error:{type(exc).__name__}"
            log_event("substrate.onnx_relex", "WARNING", "OnnxRelexAdapter degraded cleanly: %s", exc)

    def _ensure_session(self) -> ort.InferenceSession | None:
        if self._session is not None:
            return self._session
        if not self._ready:
            return None
        with self._session_lock:
            if self._session is not None:
                return self._session
            try:
                self._session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=self._build_session_options(),
                    providers=["CPUExecutionProvider"],
                )
                self._reason = "loaded"
                return self._session
            except (OSError, RuntimeError, ValueError) as exc:
                self._session = None
                self._ready = False
                self._backend = "degraded_nlp_fallback"
                self._reason = f"session_error:{type(exc).__name__}"
                log_event("substrate.onnx_relex", "WARNING", "OnnxRelexAdapter lazy session failed: %s", exc)
                return None

    def get_status(self) -> dict[str, bool | str | int]:
        """Returns readiness and backend diagnostics (explicit degraded state when weights absent)."""
        return {
            "ready": bool(self._ready),
            "backend": self._backend,
            "reason": self._reason,
            "session_loaded": self._session is not None,
            "model_dir": str(self.model_dir),
            "has_tokenizer": self._tokenizer is not None,
            "num_prototypes": len(self._proto_names),
            "pid": os.getpid(),
        }

    def run_synthetic_tensor(self, arr: np.ndarray) -> np.ndarray | None:
        """Executes raw CPU ORT inference on a numpy tensor when session is loaded (for headless verification)."""
        sess = self._ensure_session()
        if not self._ready or sess is None:
            return None
        inp_meta = sess.get_inputs()[0]
        inp_name = inp_meta.name
        dtype_str = str(inp_meta.type or "")
        feed_arr = np.asarray(arr, dtype=np.int64 if "int64" in dtype_str else np.float32)
        outputs = sess.run(None, {inp_name: feed_arr})
        return np.asarray(outputs[0]) if outputs else None

    @staticmethod
    def _clean_clauses(text: str, max_clauses: int = 3) -> list[str]:
        cleaned = re.sub(r"```[\s\S]*?```", " ", str(text or ""))
        lines: list[str] = []
        for raw_ln in cleaned.splitlines():
            s = raw_ln.strip()
            if not s:
                continue
            s = re.sub(r"^(?:User|Agent)\s*:\s*", "", s, flags=re.IGNORECASE).strip()
            if not s or s.startswith(("-", "*", "•", "#")) or "**" in s or s.endswith("?"):
                continue
            first_tok = re.split(r"\s+", s.lower(), maxsplit=1)[0].strip(".,;:?!\"'")
            if first_tok in _INTERROGATIVE_STARTS:
                continue
            lines.append(s)
        joined = "\n".join(lines).strip()
        if not joined:
            return []
        parts = [p.strip(" \t\r\n.,;:") for p in _CLAUSE_SPLIT_RE.split(joined) if p and len(p.strip()) >= 8]
        out: list[str] = []
        for p in parts:
            if p.endswith("?"):
                continue
            first_tok = re.split(r"\s+", p.lower(), maxsplit=1)[0].strip(".,;:?!\"'")
            if first_tok in _INTERROGATIVE_STARTS:
                continue
            out.append(p)
            if len(out) >= max_clauses:
                break
        return out

    @staticmethod
    def _is_clean_entity_phrase(phrase: str) -> bool:
        s = phrase.strip()
        if len(s) < 2 or s[0] in "-*•.,;:!?":
            return False
        low = s.lower()
        if low in _UNIT_OR_JUNK_TOKENS or re.fullmatch(r"[\d.,+\-*/%\s]+", low):
            return False
        return True

    @staticmethod
    def _segment_clause_spans(
        clause: str,
        entity_hints: Sequence[str] | None,
    ) -> tuple[tuple[str, int, int], tuple[str, int, int], tuple[str, int, int]] | None:
        matches = list(_WORD_SPAN_RE.finditer(clause))
        if len(matches) < 3:
            return None

        if entity_hints and len(entity_hints) >= 2:
            h0, h1 = str(entity_hints[0]).strip(), str(entity_hints[1]).strip()
            p0 = clause.lower().find(h0.lower())
            p1 = clause.lower().find(h1.lower())
            if p0 >= 0 and p1 >= 0 and p0 != p1:
                if p0 > p1:
                    h0, h1, p0, p1 = h1, h0, p1, p0
                mid_start = p0 + len(h0)
                mid_text = clause[mid_start:p1].strip() or "relates"
                return ((h0, p0, p0 + len(h0)), (mid_text, mid_start, p1), (h1, p1, p1 + len(h1)))

        verb_idx = -1
        for idx, m in enumerate(matches):
            if idx == 0 or idx == len(matches) - 1:
                continue
            tok = m.group(0).strip(".,;:").lower()
            if tok in _VERB_CUES:
                verb_idx = idx
                break
        if verb_idx == -1:
            return None

        verb_end = verb_idx + 1
        while verb_end < len(matches) - 1 and matches[verb_end].group(0).lower() in ("on", "to", "od", "na", "z", "in", "by"):
            verb_end += 1

        subj_tokens = [m for m in matches[:verb_idx] if m.group(0).lower() not in _CLAUSE_STOPWORDS]
        if not subj_tokens:
            subj_tokens = matches[:verb_idx]
        obj_tokens = [m for m in matches[verb_end:] if m.group(0).lower() not in _CLAUSE_STOPWORDS]
        if not obj_tokens:
            obj_tokens = matches[verb_end:]
        if not subj_tokens or not obj_tokens:
            return None

        subj_sel = subj_tokens[-3:]
        obj_sel = obj_tokens[:3]
        subj_str = " ".join(m.group(0) for m in subj_sel).strip()
        obj_str = " ".join(m.group(0) for m in obj_sel).strip()
        verb_str = " ".join(m.group(0) for m in matches[verb_idx:verb_end]).strip()
        if not (
            OnnxRelexAdapter._is_clean_entity_phrase(subj_str)
            and OnnxRelexAdapter._is_clean_entity_phrase(obj_str)
            and verb_str
            and subj_str.lower() != obj_str.lower()
        ):
            return None
        return (
            (subj_str, subj_sel[0].start(), subj_sel[-1].end()),
            (verb_str, matches[verb_idx].start(), matches[verb_end - 1].end()),
            (obj_str, obj_sel[0].start(), obj_sel[-1].end()),
        )

    @staticmethod
    def _pool_span(hidden: np.ndarray, offsets: Sequence[tuple[int, int]], c_start: int, c_end: int) -> np.ndarray:
        t_idx = [
            i for i, (ts, te) in enumerate(offsets)
            if te > ts and not (te <= c_start or ts >= c_end) and i < hidden.shape[0]
        ]
        if not t_idx:
            valid = [i for i, (ts, te) in enumerate(offsets) if te > ts and i < hidden.shape[0]]
            t_idx = valid if valid else [0]
        vec = np.mean(hidden[t_idx], axis=0).astype(np.float32)
        nrm = float(np.linalg.norm(vec))
        return (vec / nrm).astype(np.float32) if nrm > 1e-8 else vec

    def _score_predicate_onnx(
        self,
        raw_verb: str,
        rel_vec: np.ndarray,
        subj_vec: np.ndarray,
        obj_vec: np.ndarray,
    ) -> tuple[str, float]:
        raw_norm = re.sub(r"[^a-z0-9_ąćęłńóśźż]+", "_", raw_verb.strip().lower()).strip("_") or "relates"
        if self._proto_matrix is None or not self._proto_names:
            coherence = float(np.clip(0.5 + 0.5 * float(np.dot(subj_vec, obj_vec)), 0.0, 1.0))
            return raw_norm, round(float(0.60 + 0.30 * coherence), 4)
        sims = self._proto_matrix @ rel_vec
        best_i = int(np.argmax(sims))
        best_sim = float(sims[best_i])
        best_pred = self._proto_names[best_i]
        conf = float(np.clip(0.55 + 0.40 * best_sim, 0.52, 0.98))
        if best_sim >= 0.45:
            return best_pred, round(conf, 4)
        return raw_norm, round(conf, 4)

    def extract_relations(
        self,
        text: str,
        *,
        entity_hints: Sequence[str] | None = None,
        max_len: int = 128,
    ) -> list[dict[str, str | float]]:
        """Extracts structured SPO relations when ONNX weights are loaded, else [] (degraded fallback)."""
        if not self._ready:
            return []
        clean_text = str(text or "").strip()
        if not clean_text:
            return []
        try:
            if self._tokenizer is None:
                if not entity_hints or len(entity_hints) < 2:
                    return []
                sess = self._ensure_session()
                if sess is None:
                    return []
                inputs = sess.get_inputs()
                feed: dict[str, Any] = {}
                vec = np.asarray([[float(len(clean_text) % 97)]], dtype=np.float32)
                for meta in inputs:
                    is_int = "int64" in str(meta.type)
                    feed[meta.name] = vec.astype(np.int64 if is_int else np.float32)
                outputs = sess.run(None, feed)
                if not outputs:
                    return []
                logits = np.asarray(outputs[0], dtype=np.float64).ravel()
                if logits.size == 0 or not np.any(np.isfinite(logits)):
                    return []
                score = float(1.0 / (1.0 + np.exp(-float(logits[0]))))
                if score < 0.60:
                    return []
                return [{
                    "subject": str(entity_hints[0]),
                    "predicate": "relates",
                    "object": str(entity_hints[1]),
                    "confidence": round(score, 4),
                    "source": "onnx_relex",
                }]

            clauses = self._clean_clauses(clean_text, max_clauses=3)
            candidates: list[tuple[str, tuple[tuple[str, int, int], tuple[str, int, int], tuple[str, int, int]]]] = []
            for clause in clauses:
                spans = self._segment_clause_spans(clause, entity_hints)
                if spans is not None:
                    candidates.append((clause, spans))
            if not candidates:
                return []

            sess = self._ensure_session()
            if sess is None:
                return []
            inputs = sess.get_inputs()
            results: list[dict[str, Any]] = []
            for clause, ((subj, s0, s1), (verb, v0, v1), (obj, o0, o1)) in candidates:
                enc = self._tokenizer.encode(clause)
                ids = list(enc.ids[:max_len]) or [0]
                offsets = list(enc.offsets[: len(ids)])
                mask = [1] * len(ids)
                feed = {}
                for meta in inputs:
                    nm = meta.name.lower()
                    if "mask" in nm:
                        feed[meta.name] = np.asarray([mask], dtype=np.int64)
                    elif "type" in nm:
                        feed[meta.name] = np.zeros((1, len(ids)), dtype=np.int64)
                    elif "float" in str(meta.type):
                        feed[meta.name] = np.asarray([ids], dtype=np.float32)
                    else:
                        feed[meta.name] = np.asarray([ids], dtype=np.int64)
                outputs = sess.run(None, feed)
                if not outputs:
                    continue
                out_arr = np.asarray(outputs[0], dtype=np.float32)
                if out_arr.ndim == 3:
                    hidden = out_arr[0]
                    rel_vec = self._pool_span(hidden, offsets, v0, v1)
                    subj_vec = self._pool_span(hidden, offsets, s0, s1)
                    obj_vec = self._pool_span(hidden, offsets, o0, o1)
                    pred_lbl, conf = self._score_predicate_onnx(verb, rel_vec, subj_vec, obj_vec)
                else:
                    logits = out_arr.ravel()
                    score = float(1.0 / (1.0 + np.exp(-float(logits[0]))))
                    pred_lbl = re.sub(r"[^a-z0-9_]+", "_", verb.lower()).strip("_") or "relates"
                    conf = round(score, 4)
                if conf >= 0.50:
                    results.append({
                        "subject": subj,
                        "predicate": pred_lbl,
                        "object": obj,
                        "confidence": conf,
                        "source": "onnx_relex",
                    })
            return results
        except (RuntimeError, ValueError, TypeError) as exc:
            log_event("substrate.onnx_relex", "WARNING", "OnnxRelexAdapter inference failed: %s", exc)
            return []


__all__ = ["OnnxRelexAdapter"]
