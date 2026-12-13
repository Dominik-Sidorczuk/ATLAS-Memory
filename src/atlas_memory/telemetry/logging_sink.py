"""Ring 4 (telemetry): Structured Logging Sink, Async-Safe ContextVar Coalescing & TelemetrySink DI."""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import logging
import os
import re
import time
from collections.abc import Iterator
from logging.handlers import WatchedFileHandler
from pathlib import Path
from typing import Any

from atlas_memory.spec.constants import EPISTEMIC_REGIME_IDS
from atlas_memory.spec.contracts import (
    PrefetchTelemetryEnvelope,
    RecallSkipEnvelope,
)
from atlas_memory.spec.events import (
    OUTCOME_IDS,
    OUTCOME_NAMES,
    DiagnosticEvent,
    EventStruct,
    LifecycleEvent,
    ModuleEvent,
    RecallEvent,
    RpcEvent,
    SleepEvent,
    StateTickEvent,
    System2Event,
    WriteEvent,
    make_eid,
    recall_spans_from_dict,
    sleep_spans_from_dict,
    write_spans_from_dict,
)
from atlas_memory.spec.protocols import bind_telemetry_sink, current_request_context, current_session_id
from atlas_memory.telemetry.arrow_ring import get_unreadable_lakehouse_files_count
from atlas_memory.telemetry.pipeline import (
    _build_cognitive_state_snapshot,
    _emit_metrics_record,
    get_default_engine,
    get_metrics_path,
    record_swallow,
    set_debug_telemetry_gate,
)
from atlas_memory.telemetry.pipeline import (
    get_cognitive_homeostasis_metrics as _pipeline_homeostasis_metrics,
)
from atlas_memory.telemetry.schemas import PULSE_KEY_ALIASES

logger = logging.getLogger("atlas.agi")

# T2 (Native Columnar Vectorization): the Arrow ring uses this exact predicate to
# block DEBUG ingest while DEBUG is inactive in daemon.log (single source of truth).
set_debug_telemetry_gate(lambda: logger.isEnabledFor(logging.DEBUG))
_ORIG_EMIT_METRICS_RECORD = _emit_metrics_record

_PULSE_COALESCE_VAR: contextvars.ContextVar[tuple[str, dict[str, Any]] | None] = contextvars.ContextVar(
    "atlas_pulse_coalesce",
    default=None,
)

_ALLOWED_STRING_PULSE_KEYS: frozenset[str] = frozenset({
    "epistemic_regime",
    "regime",
    "mode",
    "phase",
    "status",
})

_CANONICAL_EVENT_KEYS: frozenset[str] = frozenset({
    "eid",
    "cid",
    "pid",
    "sid",
    "sub",
    "level",
    "outcome",
})

_INLINE_KV_KEY_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)=")
_DICT_REPR_RE = re.compile(r"\{['\"][^'\"]+['\"]\s*:")
_TAG_PREFIX_RE = re.compile(r"^\[([A-Za-z0-9_:.-]+)\]\s*(.*)$")
_IN_LOG_EVENT: contextvars.ContextVar[bool] = contextvars.ContextVar("atlas_in_log_event", default=False)

_STATE_TICK_LOG_KEYS: frozenset[str] = frozenset({
    "eid", "cid", "pid", "sid", "sub", "event", "outcome",
    "regime", "ttt_step", "ttt_step_energy", "jepa_divergence",
    "cpof_count", "cpof_severity_prob", "free_energy_nats",
    "tau0_delta", "tau1_delta", "tau2_delta",
})


def _safe_tok(val: Any, default: str = "unknown") -> str:
    s = re.sub(r"[\s='\"`]+", "_", str(val or "").strip()).strip("_")
    return s[:64] if s else default


def _quote_val(val: Any, max_len: int = 160) -> str:
    s = str(val if val is not None else "").replace("\r", " ").replace("\n", " ").replace("'", '"').strip()
    if len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return f"'{s}'"


def _canonical_outcome(raw: Any, fallback: str = "ok") -> str:
    s = str(raw or "").strip().lower()
    if s in OUTCOME_IDS:
        return OUTCOME_NAMES[OUTCOME_IDS[s]]
    if s in ("rpc_ok", "ready", "committed", "completed", "success", "passed", "mutated"):
        return "ok"
    if s in ("rpc_error", "rpc_failed", "exception", "critical", "fatal"):
        return "error"
    if s in ("rejected", "refused", "denied"):
        return "blocked"
    fb = fallback if fallback in OUTCOME_IDS else "ok"
    return OUTCOME_NAMES[OUTCOME_IDS[fb]]


def _flatten_scalar(val: Any, _depth: int = 0) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if hasattr(val, "items"):
        if _depth >= 3:
            return "dict"
        parts: list[str] = []
        for k, v in val.items():
            nk = _safe_tok(k, "")
            if nk:
                parts.append(f"{nk}={_flatten_scalar(v, _depth + 1)}")
        return " ".join(parts)
    if isinstance(val, (list, tuple, set)):
        if _depth >= 3:
            return f"seq({len(val)})"
        return ",".join(_flatten_scalar(x, _depth + 1) for x in list(val)[:8])
    s = str(val if val is not None else "").replace("\r", " ").replace("\n", " ").replace("'", '"').strip()
    return s[:80] if len(s) > 80 else s


def _flatten_dict_obj(d: dict[Any, Any]) -> str:
    return _flatten_scalar(d, _depth=0)


def _find_balanced_brace_end(text: str, start: int) -> int:
    depth = 0
    in_quote: str | None = None
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote is not None:
            escaped = True
            continue
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
    return -1


_REPR_ESCAPES: dict[str, str] = {
    "n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "a": "\a",
    "0": "\0", "\\": "\\", "'": "'", '"': '"',
}


def _parse_repr_node(text: str, i: int, depth: int) -> tuple[Any, int]:
    """Char-scanner for one Python-repr literal (dict/list/tuple/str/int/float/bool/None).

    Deterministic, single-pass, no AST. Raises ValueError outside that grammar so the
    caller falls back to the existing regex flattening. Depth-limited by `depth`.
    """
    n = len(text)
    while i < n and text[i] in " \t\n":
        i += 1
    if i >= n:
        raise ValueError("truncated repr")
    ch = text[i]
    if ch == "{":
        if depth <= 0:
            raise ValueError("repr depth exceeded")
        out: dict[Any, Any] = {}
        i += 1
        while True:
            while i < n and text[i] in " \t\n,":
                i += 1
            if i < n and text[i] == "}":
                return out, i + 1
            key, i = _parse_repr_node(text, i, depth - 1)
            while i < n and text[i] in " \t":
                i += 1
            if i >= n or text[i] != ":":
                raise ValueError("expected ':' in dict repr")
            i += 1
            val, i = _parse_repr_node(text, i, depth - 1)
            out[key] = val
            while i < n and text[i] in " \t":
                i += 1
            if i < n and text[i] == ",":
                i += 1
            elif i < n and text[i] == "}":
                return out, i + 1
            else:
                raise ValueError("expected ',' or '}' in dict repr")
    if ch in ("'", '"'):
        quote = ch
        i += 1
        buf: list[str] = []
        while i < n:
            c = text[i]
            if c == "\\":
                if i + 1 >= n:
                    raise ValueError("dangling escape")
                esc = text[i + 1]
                if esc in _REPR_ESCAPES:
                    buf.append(_REPR_ESCAPES[esc])
                    i += 2
                    continue
                if esc == "x":
                    hexs = text[i + 2 : i + 4]
                    if len(hexs) < 2:
                        raise ValueError("bad \\x escape")
                    buf.append(chr(int(hexs, 16)))
                    i += 4
                    continue
                if esc == "u":
                    hexs = text[i + 2 : i + 6]
                    if len(hexs) < 4:
                        raise ValueError("bad \\u escape")
                    buf.append(chr(int(hexs, 16)))
                    i += 6
                    continue
                raise ValueError("unsupported escape")
            if c == quote:
                return "".join(buf), i + 1
            buf.append(c)
            i += 1
        raise ValueError("unterminated string")
    if ch in ("[", "("):
        if depth <= 0:
            raise ValueError("repr depth exceeded")
        closer = "]" if ch == "[" else ")"
        items: list[Any] = []
        i += 1
        while True:
            while i < n and text[i] in " \t\n,":
                i += 1
            if i < n and text[i] == closer:
                return (tuple(items) if closer == ")" else items), i + 1
            val, i = _parse_repr_node(text, i, depth - 1)
            items.append(val)
            while i < n and text[i] in " \t":
                i += 1
            if i < n and text[i] == ",":
                i += 1
            elif i < n and text[i] == closer:
                return (tuple(items) if closer == ")" else items), i + 1
            else:
                raise ValueError("expected ',' or container close")
    if text.startswith("True", i):
        return True, i + 4
    if text.startswith("False", i):
        return False, i + 5
    if text.startswith("None", i):
        return None, i + 4
    if ch.isdigit() or ch in "+-." or text.startswith("inf", i) or text.startswith("nan", i):
        if text.startswith("inf", i) or text.startswith("nan", i):
            token = text[i : i + 3]
            return float(token), i + 3
        start = i
        if ch in "+-":
            i += 1
        seen_dot = False
        seen_exp = False
        while i < n:
            c = text[i]
            if c.isdigit():
                i += 1
            elif c == "." and not seen_dot and not seen_exp:
                seen_dot = True
                i += 1
            elif c in "eE" and not seen_exp and i + 1 < n and (text[i + 1].isdigit() or text[i + 1] in "+-"):
                seen_exp = True
                i += 2
            else:
                break
        token = text[start:i]
        try:
            return (float(token) if (seen_dot or seen_exp) else int(token)), i
        except ValueError as exc:
            raise ValueError("bad number token") from exc
    raise ValueError("unsupported repr token")


def _parse_repr_dict(text: str, max_depth: int = 8) -> dict[Any, Any] | None:
    """Fast char-scanner replacement for `ast.literal_eval` on simple dict reprs (T1).

    Returns the parsed dict, or None when the snippet is outside the supported
    grammar (callers then keep the regex-flattening fallback). Deterministic.
    """
    try:
        value, pos = _parse_repr_node(text, 0, max_depth)
    except ValueError:
        return None
    if text[pos:].strip():
        return None
    return value if hasattr(value, "items") else None


def _sanitize_detail(text: Any, max_len: int = 400) -> str:
    """Converts any Python dict repr inside `text` into flat `k=v` pairs (zero `_DICT_REPR_RE` leaks)."""
    if hasattr(text, "items"):
        s = _flatten_dict_obj(text)
    else:
        s = str(text if text is not None else "").replace("\r", " ").replace("\n", " ").strip()
    guard = 0
    while guard < 8:
        guard += 1
        m = _DICT_REPR_RE.search(s)
        if not m:
            break
        start = m.start()
        end = _find_balanced_brace_end(s, start)
        replaced = False
        if end > start:
            snippet = s[start : end + 1]
            try:
                parsed = _parse_repr_dict(snippet)
                if parsed is not None:
                    s = s[:start] + _flatten_dict_obj(parsed) + s[end + 1 :]
                    replaced = True
            except (ValueError, SyntaxError, TypeError):
                replaced = False
        if not replaced:
            s = re.sub(r"\{\s*['\"]([^'\"]+)['\"]\s*:\s*", r"\1=", s)
            s = re.sub(r",\s*['\"]([^'\"]+)['\"]\s*:\s*", r" \1=", s)
            s = re.sub(r"\{(['\"])", r"(\1", s)
    if _DICT_REPR_RE.search(s):
        s = s.replace("{", "(").replace("}", ")")
    return s[:max_len] if len(s) > max_len else s


def _dedup_kv_in_text(text: str, reserved: set[str] | frozenset[str]) -> str:
    """Neutralizes any `k=` token inside free text that collides with line keys or repeats."""
    if "=" not in text:
        return text
    seen: set[str] = set(reserved)

    def _repl(match: re.Match[str]) -> str:
        k = match.group(1)
        if k in seen:
            return f"{k}:"
        seen.add(k)
        return match.group(0)

    return _INLINE_KV_KEY_RE.sub(_repl, text)


def ensure_boot_logging(
    log_file: Path | str | None = None,
    *,
    base_dir: Path | str | None = None,
    level: int | str = logging.INFO,
) -> logging.Logger:
    """Configures `atlas.agi` logger level, console stream fallback, and `daemon.log` file handler."""
    lvl = getattr(logging, str(level).upper(), logging.INFO) if isinstance(level, str) else int(level)
    if not isinstance(lvl, int):
        lvl = logging.INFO
    if logger.level == logging.NOTSET or logger.level > lvl:
        logger.setLevel(lvl)
    if not logging.getLogger().handlers and not logger.handlers:
        logger.addHandler(logging.StreamHandler())
    target_path = (
        Path(log_file)
        if log_file is not None
        else ((Path(base_dir) / "daemon.log") if base_dir is not None else None)
    )
    if target_path is not None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        resolved = target_path.resolve()
        if not any(
            isinstance(h, logging.FileHandler)
            and Path(getattr(h, "baseFilename", "")).resolve() == resolved
            for h in (*logger.handlers, *logging.getLogger().handlers)
        ):
            fh = WatchedFlushFileHandler(target_path, encoding="utf-8")
            fh.setLevel(lvl)
            fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
            logger.addHandler(fh)
    return logger


def format_event_line(event: EventStruct) -> str:
    """Stateless pure projection of a typed Ring 0 `*Event` into a zero-duplicate `key=value` log line."""
    ctx = current_request_context()
    eid = _safe_tok(event.eid or make_eid(), "00000000")
    cid = _safe_tok(event.cid or ctx.cid or "00000000", "00000000")
    pid = int(event.pid or os.getpid())
    sid = _safe_tok(event.session_id or ctx.session_id or "hermes_default", "hermes_default")
    sub = _safe_tok(event.subsystem or "cognition", "cognition")

    if isinstance(event, WriteEvent):
        ev_kind = _safe_tok(event.event_kind or "remember", "remember")
        outcome = _safe_tok(event.outcome or "persisted", "persisted")
        vec_str = "indexed" if event.vector_indexed else "skipped"
        kv_str = "persisted" if event.kv_persisted else "noop"
        audit_str = f"sha256:{_safe_tok(event.audit_hash, 'missing')}" if (event.audit_verified and event.audit_hash) else "sha256:<not-verified>"
        chain_str = "true" if (event.audit_verified and event.audit_hash) else "false"
        wsp = event.spans
        reserved_w = {
            "eid", "cid", "pid", "sid", "sub", "event", "outcome", "key",
            "source", "conf", "rev", "action", "edges", "vector", "kv",
            "audit", "audit_chain_verified", "latency_ms", "blocked_reason",
        }
        key_clean = _dedup_kv_in_text(_sanitize_detail(event.key, 120), reserved_w)
        parts = [
            "[COG:REMEMBER]",
            f"eid={eid}",
            f"cid={cid}",
            f"pid={pid}",
            f"sid={sid}",
            f"sub={sub}",
            f"event={ev_kind}",
            f"outcome={outcome}",
            f"key={_quote_val(key_clean, 120)}",
            f"source={_safe_tok(event.source, 'user_explicit')}",
            f"conf={float(event.conf):.4g}",
            f"rev={int(event.revision)}",
            f"action={_safe_tok(event.action, outcome)}",
            f"edges={int(event.edges_added)}",
            f"vector={vec_str}",
            f"kv={kv_str}",
            f"audit={audit_str}",
            f"audit_chain_verified={chain_str}",
            f"latency_ms={float(event.latency_ms):.3f}",
            f"span_nlp_ms={float(wsp.span_nlp_ms):.3f}",
            f"span_arbitrate_ms={float(wsp.span_arbitrate_ms):.3f}",
            f"span_onnx_enc_ms={float(wsp.span_onnx_enc_ms):.3f}",
            f"span_kv_wal_ms={float(wsp.span_kv_wal_ms):.3f}",
            f"span_usearch_ms={float(wsp.span_usearch_ms):.3f}",
            f"span_ladybug_ms={float(wsp.span_ladybug_ms):.3f}",
            f"span_cpof_ms={float(wsp.span_cpof_ms):.3f}",
        ]
        if event.blocked_reason:
            br_clean = _dedup_kv_in_text(_sanitize_detail(event.blocked_reason, 80), reserved_w)
            parts.append(f"blocked_reason={_quote_val(br_clean, 80)}")
        return " ".join(parts)

    if isinstance(event, RecallEvent):
        outcome = _safe_tok(event.outcome or "admitted", "admitted")
        tag = "[COG:RECALL:SKIP]" if outcome == "skipped" else "[COG:RECALL]"
        rsp = event.spans
        reserved_r = {
            "eid", "cid", "pid", "sid", "sub", "event", "outcome", "mode",
            "decision", "query_type", "gate_reason", "threshold", "top_score",
            "tokens", "budget", "winners_cnt", "winners", "pool", "latency_ms",
        }
        gr_clean = _dedup_kv_in_text(_sanitize_detail(event.gate_reason, 64), reserved_r)
        wp_clean = _dedup_kv_in_text(_sanitize_detail(event.winners_preview or "none", 160), reserved_r)
        parts = [
            tag,
            f"eid={eid}",
            f"cid={cid}",
            f"pid={pid}",
            f"sid={sid}",
            f"sub={sub}",
            "event=recall",
            f"outcome={outcome}",
            f"mode={_safe_tok(event.mode, 'PROSE')}",
            f"decision={_safe_tok(event.decision, 'UNKNOWN')}",
            f"query_type={_safe_tok(event.query_type, 'unknown')}",
            f"gate_reason={_quote_val(gr_clean, 64)}",
            f"threshold={float(event.gate_threshold):.4f}",
            f"top_score={float(event.gate_top_score):.4f}",
            f"tokens={int(event.tokens_used)}",
            f"budget={int(event.token_budget)}",
            f"winners_cnt={int(event.winners_cnt)}",
            f"winners={_quote_val(wp_clean, 160)}",
            f"pool=kv:{int(event.ch_kv)},vec:{int(event.ch_vec)},graph:{int(event.ch_graph)},hot:{int(event.ch_hot)}",
            f"latency_ms={float(event.latency_ms):.3f}",
            f"span_onnx_q_ms={float(rsp.span_onnx_q_ms):.3f}",
            f"span_gather_ms={float(rsp.span_gather_ms):.3f}",
            f"span_bm25_ms={float(rsp.span_bm25_ms):.3f}",
            f"span_fuse_ms={float(rsp.span_fuse_ms):.3f}",
            f"span_gate_ms={float(rsp.span_gate_ms):.3f}",
            f"span_mcts_ms={float(rsp.span_mcts_ms):.3f}",
            f"span_knapsack_ms={float(rsp.span_knapsack_ms):.3f}",
        ]
        return " ".join(parts)

    if isinstance(event, System2Event):
        outcome = _safe_tok(event.outcome or "admitted", "admitted")
        reserved_s2 = {
            "eid", "cid", "pid", "sid", "sub", "event", "outcome", "decision",
            "entity", "action", "engine", "paths", "what_if_latency_ms",
            "mcts_simulations", "latency_ms", "top_outcome",
        }
        ent_clean = _dedup_kv_in_text(_sanitize_detail(event.entity, 96), reserved_s2)
        act_clean = _dedup_kv_in_text(_sanitize_detail(event.action, 96), reserved_s2)
        parts = [
            "[COG:CAUSAL]",
            f"eid={eid}",
            f"cid={cid}",
            f"pid={pid}",
            f"sid={sid}",
            f"sub={sub}",
            "event=what_if",
            f"outcome={outcome}",
            f"decision={_safe_tok(event.decision, 'UNKNOWN')}",
            f"entity={_quote_val(ent_clean, 96)}",
            f"action={_quote_val(act_clean, 96)}",
            f"engine={_safe_tok(event.engine, 'RAM')}",
            f"paths={int(event.paths_count)}",
            f"what_if_latency_ms={float(event.what_if_latency_ms):.3f}",
            f"mcts_simulations={int(event.mcts_simulations)}",
            f"latency_ms={float(event.latency_ms):.3f}",
        ]
        if event.top_outcome:
            top_clean = _dedup_kv_in_text(_sanitize_detail(event.top_outcome, 80), reserved_s2)
            parts.append(f"top_outcome={_quote_val(top_clean, 80)}")
        return " ".join(parts)

    if isinstance(event, SleepEvent):
        outcome = _safe_tok(event.outcome or "consolidated", "consolidated")
        ssp = event.spans
        parts = [
            "[COG:SLEEP]",
            f"eid={eid}",
            f"cid={cid}",
            f"pid={pid}",
            f"sid={sid}",
            f"sub={sub}",
            "event=sleep",
            f"outcome={outcome}",
            f"trigger_source={_safe_tok(event.trigger_source, 'sleep_cycle')}",
            f"records_analyzed={int(event.records_analyzed)}",
            f"records_consolidated={int(event.records_consolidated)}",
            f"records_pruned={int(event.records_pruned)}",
            f"sops_total_active={int(event.sops_total_active)}",
            f"sops_newly_baked={int(event.sops_newly_baked)}",
            f"mala_iterations={int(event.mala_iterations)}",
            f"mala_converged={'true' if event.mala_converged else 'false'}",
            f"latency_ms={float(event.latency_ms):.3f}",
            f"span_introspection_ms={float(ssp.span_introspection_ms):.3f}",
            f"span_nrem_ms={float(ssp.span_nrem_ms):.3f}",
            f"span_rem1_ms={float(ssp.span_rem1_ms):.3f}",
            f"span_rem2_ms={float(ssp.span_rem2_ms):.3f}",
            f"span_orphan_gc_ms={float(ssp.span_orphan_gc_ms):.3f}",
            f"span_wal_ms={float(ssp.span_wal_ms):.3f}",
        ]
        return " ".join(parts)

    if isinstance(event, StateTickEvent):
        parts = [
            "[COG:PULSE]",
            f"eid={eid}",
            f"cid={cid}",
            f"pid={pid}",
            f"sid={sid}",
            f"sub={sub}",
            f"event={_safe_tok(event.event_kind, 'cognitive_pulse')}",
            "outcome=ok",
            f"regime={_safe_tok(event.regime, 'COLD_IDLE')}",
            f"ttt_step={int(event.ttt_step)}",
            f"ttt_step_energy={float(event.ttt_step_energy):.6g}",
            f"jepa_divergence={float(event.jepa_divergence):.6g}",
            f"cpof_count={int(event.cpof_count)}",
            f"cpof_severity_prob={float(event.cpof_severity_prob):.6g}",
            f"free_energy_nats={float(event.free_energy_nats):.6g}",
        ]
        if float(event.tau0_delta) != 0.0:
            parts.append(f"tau0_delta={float(event.tau0_delta):.6g}")
        if float(event.tau1_delta) != 0.0:
            parts.append(f"tau1_delta={float(event.tau1_delta):.6g}")
        if float(event.tau2_delta) != 0.0:
            parts.append(f"tau2_delta={float(event.tau2_delta):.6g}")
        return " ".join(parts)

    if isinstance(event, RpcEvent):
        method_tok = _safe_tok(event.method or "unknown", "unknown")
        status_tok = _safe_tok(event.status or "ok", "ok")
        oc_val = _canonical_outcome(event.outcome or ("ok" if status_tok == "ok" else "error"), "ok")
        parts = [
            "[RPC]",
            f"eid={eid}",
            f"cid={cid}",
            f"pid={pid}",
            f"sid={sid}",
            f"sub={sub}",
            f"event=rpc_{method_tok}",
            f"outcome={oc_val}",
            f"method={method_tok}",
            f"status={status_tok}",
            f"latency_ms={float(event.latency_ms):.3f}",
        ]
        if event.sig:
            reserved_rpc = {
                "eid", "cid", "pid", "sid", "sub", "event", "outcome",
                "method", "status", "latency_ms", "sig",
            }
            sig_clean = _dedup_kv_in_text(_sanitize_detail(event.sig, 200), reserved_rpc)
            if sig_clean:
                parts.append(f"sig={_quote_val(sig_clean, 200)}")
        return " ".join(parts)

    if isinstance(event, ModuleEvent):
        tag_tok = _safe_tok(event.tag or "COG:EVENT", "COG:EVENT")
        ev_tok = _safe_tok(event.event_kind or "module_event", "module_event")
        oc_val = _canonical_outcome(event.outcome, "ok")
        parts = [
            f"[{tag_tok}]",
            f"eid={eid}",
            f"cid={cid}",
            f"pid={pid}",
            f"sid={sid}",
            f"sub={sub}",
            f"event={ev_tok}",
            f"outcome={oc_val}",
        ]
        if event.detail:
            reserved_mod = {"eid", "cid", "pid", "sid", "sub", "event", "outcome", "detail"}
            det_clean = _dedup_kv_in_text(_sanitize_detail(event.detail, 240), reserved_mod)
            if det_clean:
                parts.append(f"detail={_quote_val(det_clean, 240)}")
        return " ".join(parts)

    if isinstance(event, DiagnosticEvent):
        code_tok = _safe_tok(event.code or "unknown", "unknown")
        oc_val = _canonical_outcome(event.outcome, "ok")
        sev_tok = _safe_tok(event.severity or "warning", "warning")
        parts = [
            "[COG:DIAG]",
            f"eid={eid}",
            f"cid={cid}",
            f"pid={pid}",
            f"sid={sid}",
            f"sub={sub}",
            f"event=diag_{code_tok}",
            f"outcome={oc_val}",
            f"severity={sev_tok}",
        ]
        if event.detail:
            reserved_diag = {"eid", "cid", "pid", "sid", "sub", "event", "outcome", "severity", "detail"}
            det_clean = _dedup_kv_in_text(_sanitize_detail(event.detail, 240), reserved_diag)
            if det_clean:
                parts.append(f"detail={_quote_val(det_clean, 240)}")
        return " ".join(parts)

    # LifecycleEvent
    outcome = _canonical_outcome(event.outcome, "ok")
    reserved_lc = {
        "eid", "cid", "pid", "sid", "sub", "event", "outcome",
        "component", "tier", "status", "duration_ms", "detail", "error",
    }
    if event.component == "system_health":
        parts = [
            "[BOOT:HEALTH]",
            f"status={_safe_tok(event.status, 'READY')}",
            f"eid={eid}",
            f"cid={cid}",
            f"pid={pid}",
            f"sid={sid}",
            f"sub={sub}",
            "event=subsystem_boot",
            f"outcome={outcome}",
            f"duration_ms={float(event.duration_ms):.3f}",
        ]
        if event.detail:
            det_clean = _dedup_kv_in_text(_sanitize_detail(event.detail, 160), reserved_lc)
            parts.append(f"detail={_quote_val(det_clean, 160)}")
        if event.error:
            err_clean = _dedup_kv_in_text(_sanitize_detail(event.error, 160), reserved_lc)
            parts.append(f"error={_quote_val(err_clean, 160)}")
        return " ".join(parts)

    prefix = "[BOOT:DAG]" if sub == "runtime.boot_dag" else "[COG:LIFECYCLE]"
    parts = [
        prefix,
        f"eid={eid}",
        f"cid={cid}",
        f"pid={pid}",
        f"sid={sid}",
        f"sub={sub}",
        "event=subsystem_boot",
        f"outcome={outcome}",
        f"component={_quote_val(event.component, 64)}",
        f"tier={_safe_tok(event.tier, 'core')}",
        f"status={_safe_tok(event.status, 'READY')}",
        f"duration_ms={float(event.duration_ms):.3f}",
    ]
    if event.detail:
        det_clean = _dedup_kv_in_text(_sanitize_detail(event.detail, 160), reserved_lc)
        parts.append(f"detail={_quote_val(det_clean, 160)}")
    if event.error:
        err_clean = _dedup_kv_in_text(_sanitize_detail(event.error, 160), reserved_lc)
        parts.append(f"error={_quote_val(err_clean, 160)}")
    return " ".join(parts)


def emit_formatted_event(event: EventStruct, *, log: logging.Logger | None = None) -> str:
    """Formats `event` via `format_event_line` and emits it to the target logger."""
    line = format_event_line(event)
    if isinstance(event, (LifecycleEvent, ModuleEvent)):
        lvl = getattr(logging, str(event.level or "INFO").upper(), logging.INFO)
        if not isinstance(lvl, int):
            lvl = logging.INFO
    elif isinstance(event, DiagnosticEvent):
        lvl = getattr(logging, str(event.severity or "WARNING").upper(), logging.WARNING)
        if not isinstance(lvl, int):
            lvl = logging.WARNING
    elif isinstance(event, RpcEvent):
        if str(event.method or "") in ("ping", "get_stats", "prefetch") and str(event.status or "ok") == "ok":
            lvl = logging.DEBUG
        elif str(event.status or "ok") != "ok":
            lvl = logging.WARNING
        else:
            lvl = logging.INFO
    elif isinstance(event, WriteEvent) and event.outcome in ("blocked", "failed", "error"):
        lvl = logging.WARNING
    else:
        lvl = logging.INFO
    (log or logger).log(lvl, "%s", line)
    return line


class WatchedFlushFileHandler(WatchedFileHandler):
    """Inode-aware file handler reopening immediately upon external log rotation or unlink."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if self.stream is not None and hasattr(self.stream, "fileno"):
                if os.fstat(self.stream.fileno()).st_nlink == 0:
                    Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)
                    self.stream.close()
                    self.stream = self._open()
        except OSError:
            Path(self.baseFilename).parent.mkdir(parents=True, exist_ok=True)
        super().emit(record)
        self.flush()


def log_recall(
    query: Any = "",
    mode: str = "PROSE",
    pool_counts: dict[str, int] | None = None,
    gate_reason: str = "admitted",
    threshold: float = 0.0,
    tokens_used: int = 0,
    token_budget: int = 1500,
    winners: list[dict[str, Any]] | None = None,
    latency_ms: float | None = None,
    stems: list[str] | None = None,
    tokens_pruned: int = 0,
    knapsack_efficiency: float = 0.0,
    channel_distribution: dict[str, int] | None = None,
    spans: str | None = None,
    spans_ms: dict[str, float] | None = None,
    channel_contributions: dict[str, float] | None = None,
    pool_diagnostics: dict[str, Any] | None = None,
    onnx_q_cache_hit: bool = False,
    log: logging.Logger | None = None,
) -> None:
    """Logs admitted recall and emits single-source `RecallEvent` via `TelemetryPipeline.emit_event`."""
    if isinstance(query, PrefetchTelemetryEnvelope):
        envelope = query
    else:
        pd_map = pool_diagnostics or {}
        mode_low = str(mode or "PROSE").strip().lower()
        qt_raw = str(pd_map.get("query_type") or "").strip().lower()
        qt_val = qt_raw if qt_raw in ("prose", "symbolic") else (mode_low if mode_low in ("prose", "symbolic") else "prose")
        envelope = PrefetchTelemetryEnvelope(
            query_type=qt_val,
            gate_threshold=float(threshold),
            tokens_used=int(tokens_used),
            token_budget=int(token_budget),
            tokens_pruned=int(tokens_pruned),
            knapsack_efficiency=float(knapsack_efficiency),
            winners_cnt=len(winners or []),
            query=str(query or ""),
            mode=str(mode or "PROSE"),
            pool_counts=dict(pool_counts or {}),
            gate_reason=str(gate_reason or "admitted"),
            winners=list(winners or []),
            latency_ms=latency_ms,
            stems=stems,
            channel_distribution=channel_distribution,
            spans=spans,
            spans_ms=spans_ms,
            channel_contributions=channel_contributions,
            pool_diagnostics=pool_diagnostics,
            onnx_q_cache_hit=bool(onnx_q_cache_hit),
        )

    winner_items: list[str] = []
    for r in (envelope.winners or [])[:3]:
        subj = str(r.get("subject") or r.get("key") or "?")
        score = r.get("score")
        sc_str = f"{float(score):.2f}" if score is not None else "?"
        winner_items.append(f"{subj}:{sc_str}")
    if len(envelope.winners or []) > 3:
        winner_items.append(f"+{len(envelope.winners) - 3}")

    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    pd = envelope.pool_diagnostics or {}
    cd = envelope.channel_distribution if envelope.channel_distribution is not None else (envelope.pool_counts or {})
    cc = envelope.channel_contributions or {}
    raw_voc = str(pd.get("voc_regime") or "unknown").strip()
    voc_norm = raw_voc.upper() if raw_voc.lower() != "unknown" else "unknown"
    raw_top_sc = pd.get("gate_top_score", pd.get("max_score"))
    ev = RecallEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.read_pipeline",
        outcome="admitted",
        decision=str(pd.get("epistemic_decision") or "ADMIT").strip().upper(),
        mode=str(envelope.mode or "PROSE"),
        latency_ms=round(float(envelope.latency_ms), 3) if envelope.latency_ms is not None else 0.0,
        spans=recall_spans_from_dict(envelope.spans_ms),
        ch_kv=int(cd.get("kv", 0) or 0),
        ch_vec=int(cd.get("vec", cd.get("vector", 0)) or 0),
        ch_graph=int(cd.get("graph", 0) or 0),
        ch_hot=int(cd.get("hot", 0) or 0),
        gate_threshold=float(envelope.gate_threshold),
        gate_top_score=float(raw_top_sc) if raw_top_sc is not None else -1.0,
        tokens_used=int(envelope.tokens_used),
        token_budget=int(envelope.token_budget),
        tokens_pruned=int(envelope.tokens_pruned),
        winners_cnt=int(envelope.winners_cnt),
        winners_preview=",".join(winner_items) if winner_items else "none",
        onnx_q_cache_hit=bool(envelope.onnx_q_cache_hit),
        shannon_entropy_bits=float(pd.get("shannon_entropy_bits", 0.0) or 0.0),
        snr_ratio=float(pd.get("snr_ratio", 0.0) or 0.0),
        lemma_coverage=float(pd.get("query_lemma_coverage", pd.get("lemma_coverage", 0.0)) or 0.0),
        coherence_score=float(pd.get("coherence_score", 0.0) or 0.0),
        mcts_simulations=int(pd.get("mcts_simulations", 0) or 0),
        mcts_max_depth=int(pd.get("mcts_max_depth", 0) or 0),
        mcts_latency_us=float(pd.get("mcts_latency_us", 0.0) or 0.0),
        expected_free_energy_G=float(pd.get("expected_free_energy_G", 0.0) or 0.0),
        hazard_cost=float(pd.get("hazard_cost", 0.0) or 0.0),
        voc_regime=voc_norm,
        query_type=str(envelope.query_type or "prose").strip().lower(),
        gate_reason=str(envelope.gate_reason or "admitted")[:64],
        attrib_dense=float(cc.get("dense", 0.0) or 0.0),
        attrib_bm25=float(cc.get("bm25", 0.0) or 0.0),
        attrib_ppr=float(cc.get("ppr", 0.0) or 0.0),
        attrib_jepa=float(cc.get("jepa", 0.0) or 0.0),
        attrib_ttt=float(cc.get("ttt", 0.0) or 0.0),
        attrib_cpof_penalty=float(cc.get("cpof_penalty", 0.0) or 0.0),
        attrib_synergy=float(cc.get("synergy", 0.0) or 0.0),
        cpof_severity_prob=float(pd["cpof_severity_prob"]) if pd.get("cpof_severity_prob") is not None else None,
        u_alea_nats=float(pd["u_alea_nats"]) if pd.get("u_alea_nats") is not None else None,
        u_epist_nats=float(pd["u_epist_nats"]) if pd.get("u_epist_nats") is not None else None,
        u_contra_nats=float(pd["u_contra_nats"]) if pd.get("u_contra_nats") is not None else None,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    if _emit_metrics_record is not _ORIG_EMIT_METRICS_RECORD:
        emit_formatted_event(ev, log=log)
        _emit_metrics_record(
            event="recall",
            outcome="admitted",
            subsystem="cognitive.retrieval",
            latency_ms=ev.latency_ms,
            fields=envelope.to_metrics_fields(),
        )
        return
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_recall_skip(
    query: str | RecallSkipEnvelope,
    mode: str = "PROSE",
    pool_counts: dict[str, int] | None = None,
    gate_reason: str = "below_threshold",
    threshold: float = 0.0,
    max_score: float = 0.0,
    top_rejected: str = "",
    score_clause: str = "",
    latency_ms: float | None = None,
    stems: list[str] | None = None,
    spans: str | None = None,
    spans_ms: dict[str, float] | None = None,
    top_near_miss: dict[str, Any] | None = None,
    query_type: str | None = None,
    strict: bool = False,
    log: logging.Logger | None = None,
) -> None:
    """Logs skipped recall and emits single-source `RecallEvent` via `TelemetryPipeline.emit_event`."""
    del top_rejected, score_clause, stems, top_near_miss
    if isinstance(query, RecallSkipEnvelope):
        envelope = query
        eff_pool = dict(envelope.channel_distribution or {})
    else:
        eff_pool = dict(pool_counts or {})
        mode_norm = str(mode or "").strip().lower()
        qt_arg = str(query_type or "").strip().lower()
        if strict:
            eff_qtype = qt_arg if qt_arg in ("prose", "symbolic") else ""
        else:
            eff_qtype = qt_arg if qt_arg in ("prose", "symbolic") else (mode_norm if mode_norm in ("prose", "symbolic") else "")
        envelope = RecallSkipEnvelope(
            gate_reason=gate_reason,
            query_type=eff_qtype or qt_arg,
            gate_threshold=float(threshold),
            gate_top_score=float(max_score),
            latency_ms=float(latency_ms or 0.0),
            mode=str(mode or "").strip() or "PROSE",
            channel_distribution=eff_pool,
            spans=spans,
            spans_ms=spans_ms,
        )

    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    ev = RecallEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.read_pipeline",
        outcome="skipped",
        decision="ABSTAIN_UNKNOWN",
        mode=str(envelope.mode or "PROSE"),
        latency_ms=round(float(envelope.latency_ms), 3),
        spans=recall_spans_from_dict(envelope.spans_ms),
        ch_kv=int(eff_pool.get("kv", 0) or 0),
        ch_vec=int(eff_pool.get("vec", eff_pool.get("vector", 0)) or 0),
        ch_graph=int(eff_pool.get("graph", 0) or 0),
        ch_hot=int(eff_pool.get("hot", 0) or 0),
        gate_threshold=float(envelope.gate_threshold),
        gate_top_score=float(envelope.gate_top_score),
        tokens_used=0,
        token_budget=1500,
        tokens_pruned=0,
        winners_cnt=0,
        winners_preview="none",
        query_type=str(envelope.query_type or "unknown").strip().lower() or "unknown",
        gate_reason=str(envelope.gate_reason or "below_threshold")[:64],
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    if _emit_metrics_record is not _ORIG_EMIT_METRICS_RECORD:
        emit_formatted_event(ev, log=log)
        _emit_metrics_record(
            event="recall",
            outcome="skipped",
            subsystem="cognitive.retrieval",
            latency_ms=ev.latency_ms,
            fields=envelope.to_metrics_fields(),
        )
        return
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_remember(
    key: str,
    confidence: float,
    subject: str | None = None,
    predicate: str | None = None,
    object_: str | None = None,
    revision: int = 1,
    edges_added: int = 0,
    vector_indexed: bool = False,
    kv_persisted: bool = True,
    action: str = "persisted",
    latency_ms: float | None = None,
    source: str | None = None,
    blocked_reason: str | None = None,
    sha256_hex: str | None = None,
    sha256_payload: bytes | None = None,
    sha256_is_verified: bool = False,
    audit_entry_hash: str | None = None,
    audit_entry_verified: bool = False,
    spans: str | None = None,
    spans_ms: dict[str, float] | None = None,
    extra_fields: dict[str, Any] | None = None,
    log: logging.Logger | None = None,
) -> None:
    """Logs epistemic write outcome and emits single-source `WriteEvent`."""
    del spans
    sub_val = str(subject or key)
    pred_val = str(predicate or "state_value")
    obj_full = str(object_ if object_ is not None else "")
    obj_disp = (obj_full[:35] + "...") if len(obj_full) > 35 else obj_full
    src_val = str(source or "user_explicit")
    extra = extra_fields or {}
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    w_spans = write_spans_from_dict(spans_ms)
    gm_lat = float(extra.get("graph_mutation_latency_ms", w_spans.span_ladybug_ms) or 0.0)

    if blocked_reason:
        ev = WriteEvent(
            eid=make_eid(),
            cid=eff_cid,
            pid=os.getpid(),
            session_id=eff_sid,
            subsystem="cognition.write_pipeline",
            event_kind="remember",
            outcome="blocked",
            source=src_val,
            key=sub_val,
            subject=sub_val,
            predicate=pred_val,
            object_preview=obj_disp,
            action="blocked",
            conf=float(confidence),
            revision=int(revision),
            edges_added=0,
            vector_indexed=False,
            kv_persisted=False,
            audit_verified=False,
            audit_hash="",
            blocked_reason=str(blocked_reason),
            smt_unsat_triggered=1 if bool(extra.get("smt_unsat_triggered", False)) else 0,
            smt_unsat_core_len=int(extra.get("smt_unsat_core_len", 0) or 0),
            graph_mutation_latency_ms=gm_lat,
            oed_entropy_reduction=float(extra.get("oed_entropy_reduction", 0.0) or 0.0),
            oed_frontier_closed=int(extra.get("oed_frontier_closed", 0) or 0),
            latency_ms=round(float(latency_ms or 0.0), 3),
            spans=w_spans,
            mono_ns=time.monotonic_ns(),
            epoch_s=round(time.time(), 3),
        )
        get_default_engine().emit_event(ev, emit_log=(log is None))
        if log is not None:
            emit_formatted_event(ev, log=log)
        return

    chain_ok = False
    audit_hash_val = ""
    if sha256_payload is not None and sha256_hex:
        actual_hash = hashlib.sha256(sha256_payload).hexdigest()
        chain_ok = actual_hash == sha256_hex
        if chain_ok:
            audit_hash_val = actual_hash
    elif audit_entry_hash and audit_entry_verified:
        chain_ok = True
        audit_hash_val = str(audit_entry_hash)
    elif sha256_hex and sha256_is_verified:
        chain_ok = True
        audit_hash_val = str(sha256_hex)

    outcome = "persisted" if kv_persisted else "failed"
    ev = WriteEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.write_pipeline",
        event_kind="remember",
        outcome=outcome,
        source=src_val,
        key=sub_val,
        subject=sub_val,
        predicate=pred_val,
        object_preview=obj_disp,
        action=str(action or outcome),
        conf=float(confidence),
        revision=int(revision),
        edges_added=int(edges_added),
        unpromoted_tokens=int(extra.get("unpromoted_tokens", 0) or 0),
        vector_indexed=bool(vector_indexed),
        kv_persisted=bool(kv_persisted),
        audit_verified=chain_ok,
        audit_hash=audit_hash_val,
        smt_unsat_triggered=1 if bool(extra.get("smt_unsat_triggered", False)) else 0,
        smt_unsat_core_len=int(extra.get("smt_unsat_core_len", 0) or 0),
        graph_mutation_latency_ms=gm_lat,
        oed_entropy_reduction=float(extra.get("oed_entropy_reduction", 0.0) or 0.0),
        oed_frontier_closed=int(extra.get("oed_frontier_closed", 0) or 0),
        latency_ms=round(float(latency_ms or 0.0), 3),
        spans=w_spans,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_conflict(
    old_key: str,
    new_key: str,
    resolution: str = "superseded",
    details: str = "",
    log: logging.Logger | None = None,
) -> None:
    """Logs epistemic belief revision once as a single-source `ModuleEvent`."""
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    det = f"prior={_quote_val(old_key, 80)} posterior={_quote_val(new_key, 80)} resolution={_safe_tok(resolution, 'superseded')}"
    if details:
        det += f" info={_quote_val(_sanitize_detail(details, 120), 120)}"
    ev = ModuleEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.arbiter",
        level="info",
        tag="COG:CONFLICT",
        event_kind="conflict",
        outcome="ok",
        detail=det,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_surprise(
    target_entity: str,
    severity: str,
    discrepancy_score: float,
    expected_val: Any,
    observed_val: Any,
    action: str = "",
    log: logging.Logger | None = None,
) -> None:
    """Logs predictive-coding surprise once as a single-source `ModuleEvent`."""
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    exp_disp = _sanitize_detail(expected_val, 32)
    obs_disp = _sanitize_detail(observed_val, 32)
    det = (
        f"target={_quote_val(target_entity, 64)} severity={_safe_tok(severity)} "
        f"discrepancy={float(discrepancy_score):.4f} expected={_quote_val(exp_disp, 48)} observed={_quote_val(obs_disp, 48)}"
    )
    if action:
        det += f" action={_safe_tok(action)}"
    ev = ModuleEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.active_sensing",
        level="info",
        tag="COG:SURPRISE",
        event_kind="surprise",
        outcome="ok",
        detail=det,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_event(
    subsystem: str,
    level: str,
    message: str,
    *args: Any,
    fields: dict[str, Any] | None = None,
) -> None:
    """Canonical structured event logger routing 100% through `TelemetryEngine.emit_event`."""
    lvl = str(level or "INFO").strip().upper()
    if lvl == "EXCEPTION":
        lvl = "ERROR"
    elif lvl not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        lvl = "INFO"
    lvl_num = getattr(logging, lvl, logging.INFO)
    if not (logger.isEnabledFor(lvl_num) or lvl in ("WARNING", "ERROR", "CRITICAL")):
        return
    if _IN_LOG_EVENT.get():
        return

    tok = _IN_LOG_EVENT.set(True)
    try:
        fld_dict: dict[str, Any] = dict(fields) if fields else {}
        msg_txt = str(message)
        if args:
            if len(args) == 1 and hasattr(args[0], "items") and "%s" not in msg_txt and "%d" not in msg_txt:
                fld_dict.update(args[0])
            else:
                try:
                    msg_txt = msg_txt % args
                except (TypeError, ValueError):
                    msg_txt = f"{msg_txt} {' '.join(_flatten_scalar(a) for a in args)}"

        msg_stripped = msg_txt.strip()
        m_tag = _TAG_PREFIX_RE.match(msg_stripped)
        if m_tag:
            tag = _safe_tok(m_tag.group(1), "COG:EVENT")[:48]
            rest_msg = m_tag.group(2).strip()
        else:
            tag = "COG:ERROR" if lvl in ("ERROR", "CRITICAL") else ("COG:WARN" if lvl == "WARNING" else "COG:EVENT")
            rest_msg = msg_stripped

        explicit_kind = fld_dict.pop("event_kind", None)
        if explicit_kind:
            ev_kind = _safe_tok(explicit_kind, "module_event")
        elif "SWALLOW" in tag.upper():
            ev_kind = "swallow"
        elif lvl in ("ERROR", "CRITICAL"):
            ev_kind = "error"
        else:
            ev_kind = "module_event"

        if lvl in ("ERROR", "CRITICAL"):
            outcome = "error"
        elif "SWALLOW" in tag.upper():
            outcome = "swallowed"
        elif "BLOCKED" in rest_msg.upper() or "REFUSED" in rest_msg.upper():
            outcome = "blocked"
        elif lvl == "WARNING" and "warning" in OUTCOME_IDS:
            outcome = "warning"
        else:
            outcome = "ok"

        det_parts: list[str] = []
        if rest_msg:
            det_parts.append(_sanitize_detail(rest_msg, 280))
        seen_keys: set[str] = set(_CANONICAL_EVENT_KEYS) | {"event", "detail", "level"}
        if rest_msg:
            seen_keys.update(_INLINE_KV_KEY_RE.findall(rest_msg))
        for raw_k, val in fld_dict.items():
            norm_k = "_".join(str(raw_k).strip().lower().split())
            if not norm_k or norm_k in seen_keys:
                continue
            seen_keys.add(norm_k)
            if isinstance(val, (int, float, bool)):
                val_str = str(val)
            else:
                s_val = _sanitize_detail(val, 140)
                val_str = s_val if (s_val and re.fullmatch(r"[A-Za-z0-9_.:/-]+", s_val)) else _quote_val(s_val, 140)
            det_parts.append(f"{norm_k}={val_str}")

        detail_str = _sanitize_detail(" ".join(det_parts), 480)
        ctx = current_request_context()
        eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
        eff_sid = ctx.session_id or current_session_id() or os.environ.get("ATLAS_SESSION", "boot")
        ev = ModuleEvent(
            eid=make_eid(),
            cid=eff_cid,
            pid=os.getpid(),
            session_id=eff_sid,
            subsystem=str(subsystem or "cognition"),
            level=lvl.lower(),
            tag=tag,
            event_kind=ev_kind,
            outcome=outcome,
            detail=detail_str,
            mono_ns=time.monotonic_ns(),
            epoch_s=round(time.time(), 3),
        )
        get_default_engine().emit_event(ev, emit_log=True)
    finally:
        _IN_LOG_EVENT.reset(tok)


@contextlib.contextmanager
def pulse_coalescing(subsystem: str = "cognitive.write_transaction") -> Iterator[None]:
    """Asyncio-safe `ContextVar` coalescing transaction pulses per coroutine task."""
    token = _PULSE_COALESCE_VAR.set((subsystem, {}))
    try:
        yield
    finally:
        entry = _PULSE_COALESCE_VAR.get()
        _PULSE_COALESCE_VAR.reset(token)
        if entry is not None and entry[1]:
            log_cognitive_pulse(entry[0], entry[1])


def log_cognitive_pulse(subsystem: str, fields: dict[str, Any] | None = None) -> str | None:
    """Emits typed `[COG:PULSE]` line + single-source `StateTickEvent`."""
    ctx_entry = _PULSE_COALESCE_VAR.get()
    if ctx_entry is not None:
        if fields:
            ctx_entry[1].update(fields)
        return None
    flds = dict(fields) if fields else {}
    if "epistemic_regime" in flds and flds["epistemic_regime"] is not None:
        norm_reg = str(flds["epistemic_regime"]).strip()
        if norm_reg.upper().startswith("EPISTEMICREGIME."):
            norm_reg = norm_reg.split(".", 1)[1]
        flds["epistemic_regime"] = norm_reg
        flds.setdefault("epistemic_regime_id", EPISTEMIC_REGIME_IDS.get(norm_reg.upper(), -1))

    rejected = [
        k
        for k, v in flds.items()
        if (isinstance(v, str) and (k not in _ALLOWED_STRING_PULSE_KEYS or " " in v.strip() or len(v.strip()) > 48))
        or v is None
        or not isinstance(v, (int, float, bool, str))
    ]
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    eff_eid = make_eid()
    if rejected or not flds:
        reason_keys = ",".join(rejected) if rejected else "empty_fields"
        invalid_ev = ModuleEvent(
            eid=eff_eid,
            cid=eff_cid,
            pid=os.getpid(),
            session_id=eff_sid,
            subsystem=str(subsystem or "cognition"),
            level="warning",
            tag="WARN:PULSE_INVALID",
            event_kind="cognitive_pulse",
            outcome="invalid",
            detail=f"rejected_keys={_safe_tok(reason_keys, 'empty_fields')} n_fields={len(flds)}",
            mono_ns=time.monotonic_ns(),
            epoch_s=round(time.time(), 3),
        )
        get_default_engine().emit_event(invalid_ev, emit_log=True)
        return None

    eng = get_default_engine()
    tensor = eng.collect_tensor()
    norm_inputs: dict[str, Any] = {"lifecycle_phase": eng.get_lifecycle_phase()}
    for k, v in flds.items():
        ck = PULSE_KEY_ALIASES.get(k, k)
        if ck == "regime" and "epistemic_regime" not in norm_inputs:
            norm_inputs["epistemic_regime"] = v
        elif ck == "query_novelty" and "query_novelty_cosine_dist" not in norm_inputs:
            norm_inputs["query_novelty_cosine_dist"] = v
        else:
            norm_inputs[ck] = v
    snap = _build_cognitive_state_snapshot(tensor, norm_inputs)
    has_explicit_tau_delta = any(k in norm_inputs for k in ("tau0_delta", "tau1_delta", "tau2_delta"))
    tau0_val = float(norm_inputs["tau0_delta"]) if "tau0_delta" in norm_inputs else (0.0 if has_explicit_tau_delta else snap.tau0_delta)
    tau1_val = float(norm_inputs["tau1_delta"]) if "tau1_delta" in norm_inputs else (0.0 if has_explicit_tau_delta else snap.tau1_delta)
    tau2_val = float(norm_inputs["tau2_delta"]) if "tau2_delta" in norm_inputs else (0.0 if has_explicit_tau_delta else snap.tau2_delta)
    st_ev = StateTickEvent(
        eid=eff_eid,
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem=str(subsystem),
        lifecycle_phase=eng.get_lifecycle_phase(),
        event_kind="cognitive_pulse",
        regime=snap.epistemic_regime,
        ttt_step=snap.ttt_step,
        ttt_step_energy=snap.ttt_step_energy,
        ttt_lifetime_energy=snap.ttt_lifetime_energy,
        jepa_cosine_dist=snap.jepa_energy_cosine_dist,
        jepa_divergence=snap.jepa_divergence,
        query_novelty_dist=snap.query_novelty_cosine_dist,
        f_hier_nats=snap.f_hier_nats,
        vicreg_loss=snap.vicreg_loss,
        hopfield_energy=snap.hopfield_energy,
        effective_rank=snap.effective_rank,
        free_energy_nats=snap.free_energy_nats,
        cpof_count=snap.cpof_cycle_count,
        cpof_severity_prob=snap.cpof_severity_prob,
        stiefel_ortho_err=snap.stiefel_ortho_err,
        stiefel_evr_gain=snap.stiefel_evr_gain,
        coh_l0_l1=snap.hierarchy_coherence_l0_l1,
        coh_l1_l2=snap.hierarchy_coherence_l1_l2,
        tau0_delta=tau0_val,
        tau1_delta=tau1_val,
        tau2_delta=tau2_val,
        tau0_chord=snap.tau0_barycentric_chord_norm,
        tau1_chord=snap.tau1_barycentric_chord_norm,
        tau2_chord=snap.tau2_barycentric_chord_norm,
        u_alea_nats=snap.u_alea_nats,
        u_epist_nats=snap.u_epist_nats,
        u_contra_nats=snap.u_contra_nats,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    skip_extra = _STATE_TICK_LOG_KEYS | {
        "epistemic_regime", "epistemic_regime_id", "free_energy_F",
        "ttt_steps", "step_energy_ewma", "jepa_delta", "query_novelty",
        "cpof_severity", "cpof_cycle_count", "cpof_total_cumulative",
    }
    # V353 log/Arrow unification policy (explicit): the typed event `st_ev` and its Arrow
    # row are the canonical record; `extra_parts` are a log-only rendering of snapshot keys
    # that intentionally have no column in the StateTick schema. No key is added to the log
    # line that is not part of the same event object, so daemon.log can never diverge from
    # the Arrow stream by carrying untracked data.
    extra_parts: list[str] = []
    seen_extra: set[str] = set(skip_extra)
    for k, v in flds.items():
        nk = _safe_tok(k, "")
        if not nk or nk in seen_extra:
            continue
        seen_extra.add(nk)
        if isinstance(v, float):
            extra_parts.append(f"{nk}={v:.6g}")
        elif isinstance(v, (int, bool)):
            extra_parts.append(f"{nk}={v}")
        else:
            v_clean = _dedup_kv_in_text(_sanitize_detail(v, 48), seen_extra)
            extra_parts.append(f"{nk}={_quote_val(v_clean, 48)}")
    if extra_parts:
        eng.emit_event(st_ev, emit_log=False)
        line = format_event_line(st_ev) + " " + " ".join(extra_parts)
        logger.info("%s", line)
        return line
    eng.emit_event(st_ev, emit_log=True)
    return format_event_line(st_ev)


def log_cortex_perceive(
    entity: str,
    context: Any = None,
    modality: str = "symbolic",
    source_type: str = "user_explicit",
    log: logging.Logger | None = None,
) -> None:
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    ctx_preview = _sanitize_detail(context, 48) if context else ""
    det = f"entity={_quote_val(entity, 80)} modality={_safe_tok(modality)} source={_safe_tok(source_type)}"
    if ctx_preview:
        det += f" context={_quote_val(ctx_preview, 64)}"
    ev = ModuleEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.write_pipeline",
        level="debug",
        tag="CORTEX:PERCEIVE",
        event_kind="cortex_perceive",
        outcome="ok",
        detail=det,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_cortex_retrieve(
    query: str,
    trajectory_bonus: float = 0.0,
    candidates_fused: int = 0,
    top_score: float = 0.0,
    log: logging.Logger | None = None,
) -> None:
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    q_clean = _sanitize_detail(query, 64)
    det = (
        f"query={_quote_val(q_clean, 64)} latent_trajectory_coupled=true "
        f"bonus={float(trajectory_bonus):.4f} fused={int(candidates_fused)} top_score={float(top_score):.4f}"
    )
    ev = ModuleEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.read_pipeline",
        level="info",
        tag="CORTEX:RETRIEVE",
        event_kind="cortex_retrieve",
        outcome="ok",
        detail=det,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_active_sensing(
    writeback_key: str,
    observed_value: Any,
    status: str = "committed",
    log: logging.Logger | None = None,
) -> None:
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    val_disp = _sanitize_detail(observed_value, 64)
    det = (
        f"status={_safe_tok(status)} writeback_key={_quote_val(writeback_key, 80)} "
        f"observed_value={_quote_val(val_disp, 64)}"
    )
    ev = ModuleEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.active_sensing",
        level="info",
        tag="COG:ACTIVE_SENSING",
        event_kind="active_sensing",
        outcome=_canonical_outcome(status, "ok"),
        detail=det,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_causal(
    entity: str,
    action: str | None = None,
    engine: str = "RAM",
    paths_count: int = 0,
    top_outcome: str | None = None,
    latency_ms: float | None = None,
    log: logging.Logger | None = None,
    *,
    mcts_simulations: int = 0,
    mcts_max_depth: int = 0,
    mcts_latency_us: float = 0.0,
    expected_free_energy_G: float = 0.0,
    hazard_cost: float = 0.0,
    what_if_latency_ms: float | None = None,
    do_calculus_confounding_shift: float = 0.0,
    do_calculus_ate: float = 0.0,
    counterfactual_s3_shift: float = 0.0,
    cpof_severity_prob: float | None = None,
) -> None:
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    lat_val = round(float(latency_ms or 0.0), 3)
    wif_lat = round(float(what_if_latency_ms if what_if_latency_ms is not None else lat_val), 3)
    outcome = "admitted" if paths_count > 0 else "skipped"
    decision = "ADMIT" if paths_count > 0 else "ABSTAIN_UNKNOWN"
    ev = System2Event(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="runtime.rpc_handlers",
        outcome=outcome,
        decision=decision,
        entity=str(entity or ""),
        action=str(action or ""),
        engine=str(engine or "RAM"),
        paths_count=int(paths_count),
        top_outcome=str(top_outcome or "")[:80],
        latency_ms=lat_val,
        mcts_simulations=int(mcts_simulations),
        mcts_max_depth=int(mcts_max_depth),
        mcts_latency_us=float(mcts_latency_us),
        expected_free_energy_G=float(expected_free_energy_G),
        hazard_cost=float(hazard_cost),
        what_if_latency_ms=wif_lat,
        do_calculus_confounding_shift=float(do_calculus_confounding_shift),
        do_calculus_ate=float(do_calculus_ate),
        counterfactual_s3_shift=float(counterfactual_s3_shift),
        cpof_severity_prob=float(cpof_severity_prob) if cpof_severity_prob is not None else None,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_sleep(
    session_id: str,
    records_count: int = 0,
    pruned_count: int = 0,
    sops_count: int = 0,
    duration_ms: float | None = None,
    spans: str | None = None,
    nrem_info: str | None = None,
    rem1_info: str | None = None,
    rem2_info: str | None = None,
    spans_ms: dict[str, float] | None = None,
    log: logging.Logger | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> None:
    del spans, nrem_info, rem1_info, rem2_info
    extra = extra_fields or {}
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = (
        session_id
        if (session_id and session_id not in ("hermes_default", "boot"))
        else ""
    ) or ctx.session_id or current_session_id() or "hermes_default"
    recs_an = int(extra.get("records_analyzed", records_count) or 0)
    recs_cons = int(extra.get("records_consolidated", records_count) or 0)
    recs_pruned = int(extra.get("records_pruned", pruned_count) or 0)
    sops_active = int(extra.get("sops_total_active", sops_count) or 0)
    sops_new = int(extra.get("sops_newly_baked", 0) or 0)
    ev = SleepEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.sleep_pipeline",
        outcome="consolidated",
        trigger_source=str(extra.get("trigger_source") or "sleep_cycle")[:48],
        latency_ms=round(float(duration_ms or 0.0), 3),
        spans=sleep_spans_from_dict(spans_ms),
        replay_episodes_n=int(extra.get("replay_episodes_n", 0) or 0),
        replay_mean_G=float(extra.get("replay_mean_G", 0.0) or 0.0),
        replay_mean_mcts_us=float(extra.get("replay_mean_mcts_us", 0.0) or 0.0),
        notears_edges=int(extra.get("notears_edges", extra.get("notears_edges_discovered", 0)) or 0),
        notears_confounders=int(extra.get("notears_confounders", extra.get("latent_confounders_cnt", 0)) or 0),
        notears_h=float(extra.get("notears_h", extra.get("notears_acyclicity_h", 0.0)) or 0.0),
        notears_status=str(extra.get("notears_status") or "unknown")[:32],
        mala_iterations=int(extra.get("mala_iterations", extra.get("anneal_iterations", 0)) or 0),
        mala_converged=bool(extra.get("mala_converged", extra.get("anneal_converged", False))),
        mala_acceptance_rate=float(extra.get("mala_acceptance_rate", 0.0) or 0.0),
        coh_l0_l1_before=float(extra.get("coh_l0_l1_before", 0.0) or 0.0),
        coh_l0_l1_after=float(extra.get("coh_l0_l1_after", 0.0) or 0.0),
        coh_l1_l2_before=float(extra.get("coh_l1_l2_before", 0.0) or 0.0),
        coh_l1_l2_after=float(extra.get("coh_l1_l2_after", 0.0) or 0.0),
        lie_jepa_pairs=max(0, int(extra.get("lie_jepa_pairs", 0) or 0)),
        lie_jepa_mean_cos=float(extra.get("lie_jepa_mean_cos", 0.0) or 0.0),
        lie_jepa_delta_cos=float(extra.get("lie_jepa_delta_cos", 0.0) or 0.0),
        bary_coh_l0_l1_before=float(extra.get("bary_coh_l0_l1_before", 0.0) or 0.0),
        bary_coh_l0_l1_after=float(extra.get("bary_coh_l0_l1_after", 0.0) or 0.0),
        bary_coh_l1_l2_before=float(extra.get("bary_coh_l1_l2_before", 0.0) or 0.0),
        bary_coh_l1_l2_after=float(extra.get("bary_coh_l1_l2_after", 0.0) or 0.0),
        gw_topology_drift=float(extra.get("gw_topology_drift", 0.0) or 0.0),
        sops_total_active=sops_active,
        sops_newly_baked=sops_new,
        gmm_k_selected=int(extra.get("gmm_k_selected", 0) or 0),
        gmm_thresh_low=float(extra.get("gmm_thresh_low", 0.0) or 0.0),
        gmm_thresh_high=float(extra.get("gmm_thresh_high", 0.0) or 0.0),
        latent_confounders_cnt=int(extra.get("latent_confounders_cnt", extra.get("notears_confounders", 0)) or 0),
        records_analyzed=max(0, recs_an),
        records_consolidated=max(0, recs_cons),
        records_pruned=max(0, recs_pruned),
        mdl_schemas_baked=max(0, int(extra.get("mdl_schemas_baked", 0) or 0)),
        mala_temp_scale=float(extra.get("mala_temp_scale", 1.0) or 1.0),
        mcd_outlier_frac=float(extra.get("mcd_outlier_frac", 0.0) or 0.0),
        replay_top_k=int(extra.get("replay_top_k", 0) or 0),
        mdl_bits_saved=float(extra.get("mdl_bits_saved", 0.0) or 0.0),
        mdl_episodes_compressed=max(0, int(extra.get("mdl_episodes_compressed", 0) or 0)),
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_procedural_bake(
    sop_id: str,
    steps_count: int,
    trigger: str,
    skill_path: str | None = None,
    latency_ms: float | None = None,
    log: logging.Logger | None = None,
) -> None:
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    det = f"sop_id={_quote_val(sop_id, 64)} steps={int(steps_count)} trigger={_quote_val(trigger, 64)}"
    if skill_path:
        det += f" skill={_quote_val(skill_path, 80)}"
    if latency_ms is not None:
        det += f" duration_ms={float(latency_ms):.1f}"
    ev = ModuleEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.sop_baker",
        level="info",
        tag="COG:PROCEDURAL",
        event_kind="procedural_bake",
        outcome="ok",
        detail=det,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_skill_compilation(
    skill_name: str,
    ast_status: str = "passed",
    violations_count: int = 0,
    target_path: str | None = None,
    log: logging.Logger | None = None,
) -> None:
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    det = f"skill={_quote_val(skill_name, 64)} ast_status={_safe_tok(ast_status)} violations={int(violations_count)}"
    if target_path:
        det += f" target={_quote_val(target_path, 80)}"
    ev = ModuleEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.sop_baker",
        level="info",
        tag="COG:SKILL",
        event_kind="skill_compilation",
        outcome="ok" if str(ast_status).lower() == "passed" else "blocked",
        detail=det,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_saga_transaction(
    tx_id: str,
    action: str,
    steps_applied: list[str] | tuple[str, ...],
    status: str = "committed",
    reason: str = "",
    log: logging.Logger | None = None,
) -> None:
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    steps_str = ",".join(steps_applied) if steps_applied else "none"
    det = f"tx={_quote_val(tx_id, 64)} action={_safe_tok(action)} status={_safe_tok(status)} steps={_quote_val(steps_str, 80)}"
    if reason:
        det += f" reason={_quote_val(_sanitize_detail(reason, 80), 80)}"
    ev = ModuleEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.sleep_pipeline",
        level="info",
        tag="COG:SAGA",
        event_kind="saga_transaction",
        outcome=_canonical_outcome(status, "ok"),
        detail=det,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def get_cognitive_homeostasis_metrics() -> dict[str, Any]:
    """Returns cognitive homeostasis metrics augmented with Arrow ring & WAL/lakehouse drop counters."""
    metrics = dict(_pipeline_homeostasis_metrics())
    ring = get_default_engine().arrow_ring
    ring_stats = ring.stats()
    metrics["dropped_overflow_events"] = int(ring_stats.get("dropped_overflow_events", 0))
    metrics["corrupt_wal_segments_replaced"] = int(ring_stats.get("corrupt_wal_segments_replaced", 0))
    metrics["unreadable_lakehouse_files"] = int(get_unreadable_lakehouse_files_count())
    # V353: ring_depth is the bounded live fill - the old monotonic `total_written` read as
    # "saturated" forever after the first wrap and hid the real backlog, which now has its
    # own `ring_unflushed` field; `dropped_events` must agree with the ring overflow counter.
    _ring_capacity = int(ring_stats.get("capacity", metrics.get("ring_capacity", 0)) or 0)
    _live_rows = int(ring_stats.get("live_rows", ring_stats.get("current_rows", 0)) or 0)
    _total_written = int(ring_stats.get("total_written", metrics.get("ring_depth", 0)) or 0)
    _depth = _live_rows if _live_rows > 0 else _total_written
    metrics["ring_depth"] = min(_depth, _ring_capacity) if _ring_capacity > 0 else _depth
    metrics["ring_capacity"] = _ring_capacity
    try:
        metrics["ring_unflushed"] = int(ring.pending_wal_rows())
    except (OSError, ValueError, TypeError, RuntimeError, AttributeError) as ring_exc:
        log_event("telemetry.homeostasis", "DEBUG", "ring_unflushed fallback: %s", ring_exc)
        metrics["ring_unflushed"] = int(metrics.get("ring_unflushed", 0) or 0)
    _overflow = int(metrics["dropped_overflow_events"])
    if int(metrics.get("dropped_events", 0) or 0) != _overflow:
        metrics["dropped_events"] = max(int(metrics.get("dropped_events", 0) or 0), _overflow)
    return metrics


def log_rpc(
    method: str,
    latency_ms: float,
    is_ok: bool = True,
    sig: dict[str, Any] | None = None,
    log: logging.Logger | None = None,
) -> None:
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    status = "ok" if is_ok else "error"
    outcome = "ok" if is_ok else "error"
    sig_str = _sanitize_detail(sig, 200) if sig else ""
    ev = RpcEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="runtime.rpc",
        method=str(method or "unknown")[:64],
        status=status,
        outcome=outcome,
        latency_ms=round(float(latency_ms or 0.0), 3),
        sig=sig_str,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=(log is None))
    if log is not None:
        emit_formatted_event(ev, log=log)


def log_graph_mutation(
    edges_added: int,
    unpromoted_tokens: int = 0,
    sample_relations: list[tuple[str, str, str]] | None = None,
    session_id: str = "",
) -> None:
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = session_id or ctx.session_id or current_session_id() or "hermes_default"
    sample = ",".join(f"({s},{p},{o})" for s, p, o in sample_relations[:3]) if sample_relations else ""
    det = f"edges_added={int(edges_added)} unpromoted_tokens={int(unpromoted_tokens)}"
    if sample:
        det += f" sample={_quote_val(_sanitize_detail(sample, 140), 140)}"
    ev = ModuleEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="substrate.write_tx",
        level="debug",
        tag="GRAPH:MUTATION",
        event_kind="graph_mutation",
        outcome="ok",
        detail=det,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=True)


def log_anneal_result(
    target_entity: str,
    iterations: int,
    updated_edges: int,
    converged: bool,
    duration_ms: float,
) -> None:
    ctx = current_request_context()
    eff_cid = ctx.cid if (ctx.cid and ctx.cid != "00000000") else "00000000"
    eff_sid = ctx.session_id or current_session_id() or "hermes_default"
    det = (
        f"target={_quote_val(target_entity, 80)} iterations={int(iterations)} "
        f"updated_edges={int(updated_edges)} converged={'true' if converged else 'false'} "
        f"duration_ms={float(duration_ms):.1f}"
    )
    ev = ModuleEvent(
        eid=make_eid(),
        cid=eff_cid,
        pid=os.getpid(),
        session_id=eff_sid,
        subsystem="cognition.active_sensing",
        level="info",
        tag="COG:ANNEAL",
        event_kind="anneal_result",
        outcome="ok",
        detail=det,
        mono_ns=time.monotonic_ns(),
        epoch_s=round(time.time(), 3),
    )
    get_default_engine().emit_event(ev, emit_log=True)


class EngineTelemetrySink:
    """Ring 4 `TelemetrySink` bound directly into Ring 0 DI slots (zero dispatch globals)."""

    def log_event(self, subsystem: str, level: str, message: str, *args: Any, fields: dict[str, Any] | None = None) -> None:
        log_event(subsystem, level, message, *args, fields=fields)

    def log_recall(self, *args: Any, **kwargs: Any) -> None:
        log_recall(*args, **kwargs)

    def log_recall_skip(self, *args: Any, **kwargs: Any) -> None:
        log_recall_skip(*args, **kwargs)

    def log_remember(self, *args: Any, **kwargs: Any) -> None:
        log_remember(*args, **kwargs)

    def log_cognitive_pulse(self, *args: Any, **kwargs: Any) -> None:
        log_cognitive_pulse(*args, **kwargs)

    def log_anneal_result(self, *args: Any, **kwargs: Any) -> None:
        log_anneal_result(*args, **kwargs)

    def log_saga_transaction(self, *args: Any, **kwargs: Any) -> None:
        log_saga_transaction(*args, **kwargs)

    def log_conflict(self, *args: Any, **kwargs: Any) -> None:
        log_conflict(*args, **kwargs)

    def log_graph_mutation(self, *args: Any, **kwargs: Any) -> None:
        log_graph_mutation(*args, **kwargs)

    def log_active_sensing(self, *args: Any, **kwargs: Any) -> None:
        log_active_sensing(*args, **kwargs)

    def log_surprise(self, *args: Any, **kwargs: Any) -> None:
        log_surprise(*args, **kwargs)

    def log_cortex_perceive(self, *args: Any, **kwargs: Any) -> None:
        log_cortex_perceive(*args, **kwargs)

    def log_cortex_retrieve(self, *args: Any, **kwargs: Any) -> None:
        log_cortex_retrieve(*args, **kwargs)

    def pulse_coalescing(self, subsystem: str = "substrate.write_tx") -> Any:
        return pulse_coalescing(subsystem)

    def record_swallow(self, module: str, key: str, exc: BaseException | None) -> None:
        record_swallow(module, key, exc)

    def emit_metrics_record(self, *args: Any, **kwargs: Any) -> None:
        _emit_metrics_record(*args, **kwargs)

    def emit_event(self, event: EventStruct) -> None:
        get_default_engine().emit_event(event)

    def get_metrics_path(self) -> str:
        return get_metrics_path()


get_default_engine().set_log_event_sink(emit_formatted_event)
bind_telemetry_sink(EngineTelemetrySink())

__all__ = [
    "EngineTelemetrySink",
    "WatchedFlushFileHandler",
    "emit_formatted_event",
    "ensure_boot_logging",
    "format_event_line",
    "get_cognitive_homeostasis_metrics",
    "log_active_sensing",
    "log_anneal_result",
    "log_causal",
    "log_cognitive_pulse",
    "log_conflict",
    "log_cortex_perceive",
    "log_cortex_retrieve",
    "log_event",
    "log_graph_mutation",
    "log_procedural_bake",
    "log_recall",
    "log_recall_skip",
    "log_remember",
    "log_rpc",
    "log_saga_transaction",
    "log_skill_compilation",
    "log_sleep",
    "log_surprise",
    "logger",
    "pulse_coalescing",
]
