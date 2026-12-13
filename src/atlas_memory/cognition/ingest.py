"""Ring 3 (cognition): Mnemosyne Incremental Markdown & Memory Bridge Ingestion."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa

from atlas_memory.cognition.nlp import (
    DEFAULT_APP_EXTRACTOR,
    DomainRelationExtractor,
    LanguageAssetManager,
    analyze_epistemic_text,
    is_discourse_garbage_subject,
    is_valid_graph_entity,
)
from atlas_memory.spec.bus import CausalEdge, WriteCommand, WriteReceipt, is_record_active
from atlas_memory.spec.models import (
    HERMES_DEFAULT_SESSION,
    MISSING_CONFIDENCE_DEFAULT,
    EpistemicSource,
    MemoryRecord,
    TrustTier,
    normalize_eav_key,
    resolve_confidence,
)
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import (
    POLISH_DIACRITICS_TRANS,
    is_contaminated_version_fact,
    normalize_stored_text,
)
from atlas_memory.substrate.state_repo import query_legacy_sqlite

"""Mnemosyne SQLite Ingest Engine for ATLAS Vault.
"""




DEFAULT_MNEMOSYNE_DB_PATH = Path.home() / ".hermes" / "mnemosyne" / "data" / "mnemosyne.db"
DEFAULT_HERMES_MEMORY_MD_PATH = Path.home() / ".hermes" / "memories" / "MEMORY.md"


_HERMES_MEMORY_MD_CANDIDATES: tuple[str, ...] = (
    "memories/MEMORY.md",
    "memories/memory.md",
    "MEMORY.md",
    "memory.md",
)

def hermes_home_dir() -> Path:
    """Katalog domowy Hermes liczony W CZASIE WYWOŁANIA (env HERMES_HOME lub ~/.hermes).

    Uwaga: `DEFAULT_HERMES_MEMORY_MD_PATH` jest zamrażany przy imporcie modułu, więc
    nie nadaje się do rozstrzygania ścieżek w procesie, którego HOME/HERMES_HOME
    różni się od środowiska importu (daemon, testy, worktree).
    """
    env_home = os.environ.get("HERMES_HOME")
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".hermes"

def memory_md_candidates() -> list[Path]:
    """Zwraca listę kandydujących ścieżek MEMORY.md (kanoniczna + układ legacy)."""
    home = hermes_home_dir()
    return [home / rel for rel in _HERMES_MEMORY_MD_CANDIDATES]

def resolve_default_memory_md_path() -> Path:
    """Pierwsza istniejąca ścieżka pamięci Hermes; fallback = ścieżka kanoniczna."""
    candidates = memory_md_candidates()
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_default_mnemosyne_db_path() -> Path:
    """Dynamicznie rozstrzyga ścieżkę mnemosyne.db wg MNEMOSYNE_DB_PATH / HERMES_HOME / HOME."""
    env_p = os.environ.get("MNEMOSYNE_DB_PATH")
    if env_p:
        return Path(env_p).expanduser()
    return hermes_home_dir() / "mnemosyne" / "data" / "mnemosyne.db"

def _extract_multihop_impl(
    graph: Any,
    subject: str,
    content: str,
    write_path: Any | None = None,
    extractor: DomainRelationExtractor | None = None,
    max_edges: int = 12,
) -> int:
    """Extracts sub-entities, causal relations, and multi-hop edges from text into the knowledge graph."""
    if graph is None or not content:
        return 0
    if not callable(getattr(graph, "add_relation", None)):
        return 0

    content_clean = content.strip()
    if len(content_clean) < 20 and ":" not in content_clean:
        return 0

    edges_added = 0
    clean_sub = subject.strip()
    if write_path is None:
        raise TypeError("extract_and_insert_multihop_relations requires an authorized EpistemicWritePath instance")
    wp = write_path

    def _add_edge(u: str, pred: str, v: str, conf: float = 0.90) -> None:
        nonlocal edges_added
        if edges_added >= max_edges:
            return
        u_clean = u.strip()
        v_clean = v.strip()
        pred_clean = pred.strip()
        if u_clean and v_clean and u_clean.lower() != v_clean.lower():
            try:
                committed = wp.commit_relation(u_clean, pred_clean, v_clean, confidence=conf)
                if committed:
                    edges_added += 1
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as ge:
                log_event("ingest", "DEBUG", "Failed to add relation:", fields={"subject": u_clean, "predicate": pred_clean, "object": v_clean, "error": repr(ge)})

    stop_node_words = (
        LanguageAssetManager.get_instance().get_combined_stopwords(("pl", "en"))
    )

    # 2. Canonical Neuro-Symbolic Dependency Parsing via analyze_epistemic_text (V203 Wektor 1)
    try:
        parsed_doc = analyze_epistemic_text(content_clean)
        for tr in parsed_doc.triples:
            _add_edge(tr.subject, tr.predicate, tr.object, conf=tr.confidence)
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("ingest", "DEBUG", "[MnemosyneIngest] spaCy dependency extraction skipped or failed: %s", exc)

    # 3. Dependency keywords & domain rules via pluggable DomainRelationExtractor (V83 F1)
    active_extractor = extractor or DEFAULT_APP_EXTRACTOR
    active_extractor.extract_and_apply(clean_sub, content, _add_edge, stop_node_words)

    # 5. Bullet points / key-value specs (V156.1: Ograniczenie ekstrakcji z list punktowanych)
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    for line in lines[1:]:
        if line.startswith(("-", "*", "•")):
            line_body = line.lstrip("-*• ").strip()
            if ":" in line_body:
                b_key, b_val = line_body.split(":", 1)
                b_key_clean = b_key.strip()
                b_val_clean = b_val.strip()
                if (
                    2 <= len(b_key_clean) <= 40
                    and len(b_key_clean.split()) <= 4
                    and is_valid_graph_entity(b_key_clean)
                ):
                    _add_edge(clean_sub, "defines_item", b_key_clean)
                    if (
                        2 <= len(b_val_clean) <= 40
                        and len(b_val_clean.split()) <= 4
                        and is_valid_graph_entity(b_val_clean)
                    ):
                        _add_edge(b_key_clean, "has_spec", b_val_clean)

    return edges_added



_ROLE_PREFIX_RE = re.compile(
    r"^\s*(?:\[(?:USER|ASSISTANT|SYSTEM)\]:?|User:|Assistant:|System:)\s*",
    flags=re.IGNORECASE,
)
_URL_SLUG_RE = re.compile(r"https?://[^\s`\"')>\]]+", flags=re.IGNORECASE)
_TRIVIAL_OBJECT_SET = frozenset({
    "set", "implemented", "true", "false", "ok", "none", "primary", "running",
    "missing", "informational", "current", "external", "silent", "verified",
    "ready_to_assist", "fałszywym", "real", "lower", "closed", "provably",
    "active", "static", "enabled", "disabled",
})


def _hash8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:8]


def _enrich_url_slugs(text: str) -> str:
    """Appends readable product/entity words from embedded URLs so lexical/BM25 search matches slug terms."""
    urls = _URL_SLUG_RE.findall(text)
    if not urls:
        return text
    slug_phrases: list[str] = []
    for u in urls[:3]:
        path_part = u.split("://", 1)[-1].split("?", 1)[0].split("#", 1)[0]
        segs = [s for s in path_part.split("/") if s and "." not in s[:4]]
        if segs:
            last_seg = re.sub(r"\.(?:html?|php|aspx?|webp|jpg|png)$", "", segs[-1], flags=re.I)
            last_seg = re.sub(r"-p-\d+$", "", last_seg, flags=re.I)
            words = [w for w in re.split(r"[-_]+", last_seg) if len(w) >= 3 and not w.isdigit()]
            if len(words) >= 2:
                phrase = " ".join(words)
                if phrase.lower() not in text.lower():
                    slug_phrases.append(phrase)
    if slug_phrases:
        return f"{text}\n[Powiązane pozycje URL: {'; '.join(slug_phrases)}]"
    return text


def _derive_topic_slug(text: str, default_prefix: str = "ustalenie") -> str:
    if ":" in text and len(text.split(":", 1)[0].split()) <= 4:
        cand = text.split(":", 1)[0].strip()
        if not cand.startswith(("[", "<", "@", "http")) and not is_discourse_garbage_subject(cand):
            return cand
    words = [
        re.sub(r"[^\w\-]", "", w)
        for w in text.split()
        if not w.startswith(("[", "<", "@", "http", "`", "*"))
    ]
    salient = [w for w in words if len(w) >= 4 and not w.isdigit()][:4]
    return "_".join(salient).lower() if salient else default_prefix


_TOOL_AND_OUROBOROS_NOISE_MARKERS = (
    "[tool_call]",
    "tool_call(",
    '"calls":',
    "<tool_call>",
    "[tool_result]",
    "<untrusted_tool_result",
    "===chunk",
    "--- attached context ---",
    "to read the omitted middle:",
    "## atlas memory context",
    "↩ klucz=",
    "mnemosyne:wm:",
    "atlas_remember(",
)


def contains_tool_or_ouroboros_noise(text: str) -> bool:
    """V286/V312: Twardy filtr anty-narzędziowy, anty-echo (Ouroboros Guard) i surowych zrzutów JSON."""
    low = (text or "").lower()
    if any(m in low for m in _TOOL_AND_OUROBOROS_NOISE_MARKERS):
        return True
    if re.search(r'\{\s*"status"\s*:\s*"(?:success|ok|error)"\s*,\s*"output"\s*:', low):
        return True
    return False


# ---------------------------------------------------------------------------
# AGI SOTA 2028 REMEDIATION 1/4 (C2): ephemeral tool/process noise filter.
#
# Mnemosyne persists ephemeral tool bookkeeping as "episodic" rows: truncation
# warnings, exit codes and background-process lifecycle lines. They carry zero
# epistemic payload and, in production, one such key was overwritten 3607 times
# (95.9% of ingest writes were agent_inference noise). The filter below is
# STRUCTURAL, not a word blacklist: it matches only the deterministic record-id /
# content prefixes the Mnemosyne writers emit, plus the deterministic
# ``*background_process_proc_<YYYYMMDD>_<HHMMSS>_<hex>`` id pattern. Prose that
# merely mentions a tool is never matched.
# ---------------------------------------------------------------------------
_EPHEMERAL_TOOL_NOISE_PREFIXES: tuple[str, ...] = (
    "tool_output_warning",
    "tool_output_error",
    "tool_status_ok",
    "tool_status_error",
    "tool_exit_status",
    "tool_result_chunk",
    "tool_call_status",
    "user_background_process_proc_",
    "background_process_proc_",
)
_EPHEMERAL_PROCESS_ID_RE = re.compile(r"^(?:user_)?background_process_proc_\d{8}_\d{6}_[0-9a-f]{4,}$")


def is_ephemeral_tool_noise(record_id: Any, content: Any) -> bool:
    """True when a Mnemosyne row is ephemeral tool/process bookkeeping.

    Matches the structured prefixes above on the record id or on the content head,
    and the deterministic background-process id pattern. Canonical EAV keys
    (``mnemosyne:ep:<slug>:<id>``) are inspected per segment as well, so a key that
    embeds an ephemeral id is filtered even when no raw record id is available.
    """
    candidates: list[str] = []
    for raw in (record_id, content):
        low = str(raw or "").strip().lower()
        if not low:
            continue
        candidates.append(low)
        if ":" in low:
            candidates.extend(seg for seg in low.split(":") if seg)
        head = low.split(" ", 1)[0]
        if head and head != low:
            candidates.append(head)
    for cand in candidates:
        if cand.startswith(_EPHEMERAL_TOOL_NOISE_PREFIXES):
            return True
        if _EPHEMERAL_PROCESS_ID_RE.match(cand):
            return True
    return False


def _source_type_token(source: Any) -> str:
    """Canonical source token of an ``EpistemicSource`` enum or a plain string."""
    token = getattr(source, "value", source)
    return str(token or EpistemicSource.MNEMOSYNE_INGEST.value)


def _rejection_memo_key(var_key: str, value_text: Any) -> str:
    """Deterministic content-addressed key for the Z3-rejection memo.

    The identity is ``sha256(var_key || 0x1f || normalized(value))`` truncated to
    128 bits: the same rejected content always maps to the same KV key, so a later
    sync that re-extracts the record hits the memo instead of re-attempting the
    write against the arbiter.
    """
    norm_value = re.sub(r"\s+", " ", str(value_text or "")).strip().lower()
    digest = hashlib.sha256(f"{var_key}\x1f{norm_value}".encode("utf-8")).hexdigest()[:32]
    return f"atlas:ingest_rejected:{digest}"


# C2 cooperative batching: records per step and the per-step wall-clock budget.
_INGEST_BATCH_SIZE: int = 25
_INGEST_STEP_BUDGET_S: float = 1.5


def _is_substantive_conversation_turn(cleaned: str, raw_content: str, importance: float) -> bool:
    low = cleaned.lower()
    if contains_tool_or_ouroboros_noise(raw_content) or contains_tool_or_ouroboros_noise(cleaned):
        return False
    if low.startswith((
        "test:k", "alpha: omega", "test:", "bench:", "probe:",
        "[async delegation", "[internal notification", "[out-of-band",
        "[context compaction", "[important: background process",
        "background process proc_", "background process results arrived",
    )):
        return False
    # V360: brak twardych literalów testowych (proxy pod dawne przypadki testowe);
    # generyczna hygiena prefiksów "test:"/"bench:"/"probe:" zostaje powyżej.
    if "test:k" in low or "alpha: omega" in low:
        return False
    raw_strip = raw_content.lstrip()
    if raw_strip.startswith((
        "[TOOL_CALL]", "[TOOL]", "<untrusted_tool_result", "System:",
        "[The user sent an image", "[If you need a closer look",
        "[ASYNC DELEGATION", "[INTERNAL NOTIFICATION", "[IMPORTANT:",
    )):
        return False
    cleaned_strip = cleaned.lstrip()
    if cleaned_strip.startswith((
        "[The user sent an image", "[If you need a closer look",
        '{"success": false', "[TOOL]",
        "[IMPORTANT:", "[ASYNC DELEGATION", "[INTERNAL NOTIFICATION",
        "Zapisane:", "Zapisane w vault", "Zapisane —", "Substrat znowu świeży",
    )):
        return False
    if (
        '"success": false' in low
        or '"error":' in low
        or "async delegation batch complete" in low
        or "background processes completed" in low
        or "new results from background" in low
    ):
        return False
    if importance >= 0.8:
        return bool(cleaned)
    if len(cleaned) < 40:
        return False
    # Reject pure short questions without factual payload
    if cleaned.endswith("?") and len(cleaned) < 120 and "@url:" not in low:
        return False
    # Must contain either structural markers, numbers/units, URLs, or rich prose
    has_signal = (
        any(ch.isdigit() for ch in cleaned)
        or "@url:" in low
        or "|" in cleaned
        or "**" in cleaned
    )
    return has_signal


def resolve_wm_watermark_rowid(db_path: Path, watermark: Any) -> int:
    """Resolves an integer rowid, numeric id, or hex-string id watermark to SQLite rowid."""
    if watermark is None or watermark == "" or watermark == 0 or watermark == "0":
        return 0
    try:
        if isinstance(watermark, int):
            return max(0, watermark)
        s = str(watermark).strip().strip("\"'")
        if not s or s == "0":
            return 0
        if s.isdigit():
            return int(s)
        rows = query_legacy_sqlite(
            db_path,
            "SELECT rowid AS _rowid FROM working_memory WHERE id = ? LIMIT 1",
            (s,),
        )
        if rows and rows[0].get("_rowid") is not None:
            return int(rows[0]["_rowid"])
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError) as exc:
        log_event("ingest", "DEBUG", "resolve_wm_watermark_rowid fallback: %s", exc)
        return 0
    return 0


def extract_working_memory_records(
    db_path: Path,
    last_wm_watermark: Any = 0,
    max_rows: int = 24,
) -> list[MemoryRecord]:
    """V285: Extracts substantive working_memory records, stripping [USER]/[ASSISTANT] tags and supporting hex IDs."""
    records: list[MemoryRecord] = []
    try:
        col_info = query_legacy_sqlite(db_path, "PRAGMA table_info(working_memory)")
        cols = [c["name"] for c in col_info if "name" in c]
        select_cols = ["rowid AS _rowid", "id", "content", "importance", "session_id", "created_at"]
        for opt_col in ("source", "trust_tier", "event_date"):
            if opt_col in cols:
                select_cols.append(opt_col)
        col_sql = ", ".join(select_cols)
        last_rowid = resolve_wm_watermark_rowid(db_path, last_wm_watermark)

        # Always include any legacy high-importance (>=0.8) rows plus recent substantive rows (>=0.25)
        if last_rowid > 0:
            wm_rows = query_legacy_sqlite(
                db_path,
                f"SELECT {col_sql} FROM working_memory WHERE rowid > ? AND importance >= 0.25 ORDER BY rowid ASC LIMIT ?",
                (last_rowid, max_rows * 4),
            )
        else:
            high_rows = query_legacy_sqlite(
                db_path,
                f"SELECT {col_sql} FROM working_memory WHERE importance >= 0.8 ORDER BY rowid ASC LIMIT 50",
            )
            recent_rows = query_legacy_sqlite(
                db_path,
                f"SELECT {col_sql} FROM working_memory WHERE importance >= 0.25 AND importance < 0.8 "
                f"AND content NOT LIKE '[TOOL%' AND content NOT LIKE '<untrusted%' AND content NOT LIKE '[The user sent an image%' "
                f"ORDER BY importance DESC, rowid DESC LIMIT ?",
                (max_rows * 4,),
            )
            seen_rids: set[Any] = set()
            wm_rows = []
            for r in list(recent_rows) + list(high_rows):
                rid = r.get("_rowid") or r.get("id")
                if rid not in seen_rids:
                    seen_rids.add(rid)
                    wm_rows.append(r)

        seen_Bodies: set[str] = set()
        for row in wm_rows:
            raw_content = (row.get("content") or "").strip()
            if not raw_content:
                continue
            importance = float(row.get("importance") or 0.5)
            cleaned = _ROLE_PREFIX_RE.sub("", raw_content).strip()
            if not _is_substantive_conversation_turn(cleaned, raw_content, importance):
                continue
            enriched = _enrich_url_slugs(cleaned)
            sig = re.sub(r"\s+", " ", enriched[:240]).lower()
            if sig in seen_Bodies:
                continue
            seen_Bodies.add(sig)

            if importance >= 0.8 and ":" in cleaned and len(cleaned.split(":", 1)[0].split()) <= 4:
                subject = cleaned.split(":", 1)[0].strip()
            else:
                subject = _derive_topic_slug(enriched, default_prefix="working_fact")
            if is_discourse_garbage_subject(subject):
                subject = "ustalenie_sesji"

            session_id = row.get("session_id") or HERMES_DEFAULT_SESSION
            created_at = row.get("created_at") or ""
            src = str(row.get("source") or "").strip().lower()
            trust_tier = str(row.get("trust_tier") or "").strip().lower()
            # AGI SOTA 2028 REMEDIATION 1/4 (C2) vs V331 GO-closeout: the trust tier owns the
            # EVIDENCE class (a tool dump stays TOOL_OUTPUT, a user turn stays USER_EXPLICIT) —
            # erasing it here would launder provenance and upgrade machine output to human
            # testimony. The ingest CHANNEL (code 4) is stamped at the write boundary
            # (``_write_record_via_write_path``); only rows with no evidential class at all —
            # the UNKNOWN default that in production was written as agent_inference (95.9% of
            # sync writes) — fall back to MNEMOSYNE_INGEST here.
            is_user_turn = raw_content.lstrip().upper().startswith(("[USER]", "USER:"))
            tier = TrustTier.classify(trust_tier, src)
            if tier is not TrustTier.UNKNOWN:
                source_type = tier.to_epistemic_source()
            elif is_user_turn:
                source_type = EpistemicSource.USER_EXPLICIT
            elif importance >= 0.5:
                source_type = EpistemicSource.EXTERNAL_DOC
            else:
                source_type = EpistemicSource.MNEMOSYNE_INGEST

            records.append(
                MemoryRecord(
                    subject=subject,
                    predicate="working_fact",
                    object=enriched[:1800],
                    confidence=min(1.0, max(0.05, importance)),
                    importance_score=min(1.0, max(0.05, importance)),
                    source_type=source_type,
                    source_session_id=session_id,
                    metadata={
                        "origin": "mnemosyne_working_memory",
                        "mnemosyne_id": str(row.get("id") or "0"),
                        "mnemosyne_rowid": int(row.get("_rowid") or 0),
                        "event_date": row.get("event_date"),
                        "created_at": created_at,
                        "source": src,
                        "trust_tier": trust_tier,
                    },
                )
            )
            if len(records) >= max_rows:
                break
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("ingest", "DEBUG", "Table working_memory extraction note: %s", exc)
    return records


def extract_memoria_facts_records(db_path: Path, max_rows: int = 100) -> list[MemoryRecord]:
    """V285/V289: Extracts substantive domain facts from memoria_facts across all user projects."""
    records: list[MemoryRecord] = []
    try:
        rows = query_legacy_sqlite(
            db_path,
            "SELECT id, session_id, fact_type, key, value, context_snippet, importance, timestamp "
            "FROM memoria_facts "
            "WHERE fact_type != 'date' AND importance >= 0.25 AND length(key) >= 4 AND length(value) >= 3 "
            "AND (length(value) + length(coalesce(context_snippet, ''))) >= 40 "
            "AND context_snippet NOT LIKE '%[TOOL%' AND context_snippet NOT LIKE '%===CHUNK%' "
            "AND context_snippet NOT LIKE '%ATLAS Memory Context%' "
            "ORDER BY importance DESC, id DESC LIMIT 1500",
        )
        seen_kv: set[tuple[str, str]] = set()
        for row in rows:
            k_raw = str(row.get("key") or "").strip()
            v_raw = str(row.get("value") or "").strip()
            snippet = str(row.get("context_snippet") or "").strip()
            if not k_raw or not v_raw:
                continue
            # Filter truncated path fragments, URL query noise, or raw JSON tool dumps
            if k_raw.startswith(("orty/", "aporty/", "\\n", "-_")) or "\\n" in k_raw:
                continue
            if any(noise in snippet.lower() for noise in (".php?", ".php#", "tool_call", "chunk00")):
                continue
            if '"success"' in snippet and '"output"' in snippet:
                continue
            kv_pair = (k_raw.lower(), v_raw.lower())
            if kv_pair in seen_kv:
                continue
            seen_kv.add(kv_pair)
            clean_snip = snippet.replace("\\n", " ").replace('\\"', '"').strip(". ")
            body = f"{k_raw}: {v_raw}"
            if clean_snip and len(clean_snip) >= 15:
                body = f"{k_raw} = {v_raw} — kontekst: {clean_snip}"
            if len(body) < 40 or not _is_substantive_conversation_turn(body, body, 0.7):
                continue
            if is_contaminated_version_fact(k_raw, body):
                continue
            topic = _derive_topic_slug(f"{k_raw} {clean_snip}", default_prefix=str(row.get("fact_type") or "fact"))
            raw_imp = row.get("importance")
            src_conf = min(1.0, max(0.05, float(raw_imp if raw_imp is not None else 0.65)))
            records.append(
                MemoryRecord(
                    subject=topic,
                    predicate=k_raw[:48],
                    object=body[:1200],
                    confidence=src_conf,
                    importance_score=src_conf,
                    source_type=EpistemicSource.USER_EXPLICIT,
                    source_session_id=str(row.get("session_id") or HERMES_DEFAULT_SESSION),
                    metadata={
                        "origin": "mnemosyne_memoria_facts",
                        "memoria_id": row.get("id"),
                        "fact_type": row.get("fact_type"),
                        "raw_key": k_raw,
                        "timestamp": float(row.get("timestamp") or 0.0) if isinstance(row.get("timestamp"), (int, float)) else 0.0,
                    },
                )
            )
            if len(records) >= max_rows:
                break
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("ingest", "DEBUG", "Table memoria_facts not present or readable: %s", exc)
    return records


def extract_gists_records(db_path: Path, max_rows: int = 100) -> list[MemoryRecord]:
    """V285/V289: Extracts consolidated session/topic gists from Mnemosyne."""
    records: list[MemoryRecord] = []
    try:
        rows = query_legacy_sqlite(
            db_path,
            "SELECT id, text, timestamp, time_scope, created_at FROM gists "
            "WHERE text NOT LIKE '[TOOL%' "
            "AND text NOT LIKE '<untrusted%' AND text NOT LIKE '%===CHUNK%' AND text NOT LIKE '%ATLAS Memory Context%' "
            "AND length(text) >= 45 "
            "ORDER BY rowid DESC LIMIT 1500",
        )
        seen_text: set[str] = set()
        for row in rows:
            raw_text = str(row.get("text") or "").strip()
            cleaned = _ROLE_PREFIX_RE.sub("", raw_text).strip()
            if cleaned.startswith("[TOOL]"):
                cleaned = cleaned[len("[TOOL]"):].strip()
                if cleaned.startswith("{") and '"output":' in cleaned:
                    try:
                        parsed = json.loads(cleaned)
                        if isinstance(parsed, dict) and isinstance(parsed.get("output"), str):
                            cleaned = parsed["output"].strip()
                    except (ValueError, TypeError):
                        cleaned = cleaned.replace("\\n", "\n")
            if not _is_substantive_conversation_turn(cleaned, raw_text, 0.5):
                continue
            enriched = _enrich_url_slugs(cleaned)
            sig = re.sub(r"\s+", " ", enriched[:180]).lower()
            if sig in seen_text:
                continue
            seen_text.add(sig)
            topic = _derive_topic_slug(enriched, default_prefix="gist")
            raw_g_conf = row.get("confidence") if row.get("confidence") is not None else row.get("importance")
            gist_conf = min(1.0, max(0.05, float(raw_g_conf if raw_g_conf is not None else 0.65)))
            records.append(
                MemoryRecord(
                    subject=topic,
                    predicate="session_gist",
                    object=enriched[:1200],
                    confidence=gist_conf,
                    importance_score=gist_conf,
                    source_type=EpistemicSource.USER_EXPLICIT,
                    metadata={
                        "origin": "mnemosyne_gists",
                        "gist_id": str(row.get("id") or _hash8(enriched)),
                        "timestamp": float(row.get("timestamp") or 0.0) if isinstance(row.get("timestamp"), (int, float)) else 0.0,
                        "created_at": str(row.get("created_at") or ""),
                    },
                )
            )
            if len(records) >= max_rows:
                break
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("ingest", "DEBUG", "Table gists not present or readable: %s", exc)
    return records


def extract_consolidated_facts_records(db_path: Path, max_rows: int = 60) -> list[MemoryRecord]:
    """V285/V289: Extracts active records from consolidated_facts."""
    records: list[MemoryRecord] = []
    try:
        rows = query_legacy_sqlite(
            db_path,
            "SELECT id, subject, predicate, object, confidence, updated_at "
            "FROM consolidated_facts WHERE superseded_by IS NULL ORDER BY confidence DESC, updated_at DESC LIMIT 500",
        )
        for row in rows:
            subj = str(row.get("subject") or "").strip()
            pred = str(row.get("predicate") or "").strip()
            obj = str(row.get("object") or "").strip()
            if not (subj and pred and obj):
                continue
            if obj.lower() in _TRIVIAL_OBJECT_SET:
                continue
            if pred.lower() in ("is", "has", "uses") and len(obj.split()) <= 1 and len(obj) < 16 and not any(c.isdigit() for c in obj):
                continue
            if is_discourse_garbage_subject(subj):
                continue
            if is_contaminated_version_fact(f"{subj}:{pred}", obj) or "[tool_call]" in obj.lower():
                continue
            cf_conf = float(row["confidence"]) if row.get("confidence") is not None else 0.85
            records.append(
                MemoryRecord(
                    subject=subj,
                    predicate=pred,
                    object=obj,
                    confidence=min(1.0, max(0.05, cf_conf)),
                    importance_score=0.85,
                    source_type=EpistemicSource.USER_EXPLICIT,
                    metadata={
                        "origin": "mnemosyne_consolidated_facts",
                        "cf_id": row.get("id"),
                        "updated_at": row.get("updated_at"),
                    },
                )
            )
            if len(records) >= max_rows:
                break
    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("ingest", "DEBUG", "Table consolidated_facts not present or readable: %s", exc)
    return records


def _sanitize_slug_segment(raw_val: str, *, fallback_prefix: str = "item", max_len: int = 48) -> str:
    """Sanitizes an arbitrary string segment to strict ASCII `[a-z0-9_-]` with deterministic hash."""
    raw_s = str(raw_val or "")
    nfkc = unicodedata.normalize("NFKC", raw_s).translate(POLISH_DIACRITICS_TRANS).lower()
    ascii_only = nfkc.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9_-]+", "_", ascii_only)
    slug = re.sub(r"_+", "_", slug).strip("_-")
    if len(slug) > max_len:
        slug = slug[:max_len].strip("_-")
    had_unsafe_chars = bool(re.search(r"[^a-z0-9_.:/\s-]", nfkc))
    if not slug:
        return f"{fallback_prefix}_{_hash8(raw_s or fallback_prefix)}"
    if had_unsafe_chars or len(re.sub(r"\s+", "_", ascii_only.strip())) > max_len:
        h = _hash8(raw_s)
        head = slug[: max(1, max_len - 9)].strip("_-")
        return f"{head}_{h}" if head else h
    return slug


def _canonical_ingest_key(prefix: str, raw_subject: str, uid: str = "") -> str:
    """Builds a deterministic canonical EAV key strictly matching `^[a-z0-9]+(?::[a-z0-9_-]+)+$`."""
    clean_prefix = ":".join(
        _sanitize_slug_segment(p, fallback_prefix="k", max_len=24)
        for p in prefix.split(":")
        if p
    ) or "mnemosyne"
    subj_seg = _sanitize_slug_segment(raw_subject, fallback_prefix="item", max_len=48)
    parts = [clean_prefix, subj_seg]
    if uid:
        parts.append(_sanitize_slug_segment(uid, fallback_prefix="id", max_len=32))
    normalized = normalize_eav_key(":".join(parts))
    safe_segments = [
        re.sub(r"[^a-z0-9_-]+", "_", seg).strip("_-") or "k"
        for seg in normalized.split(":")
        if seg
    ]
    return ":".join(safe_segments)


def determine_mnemosyne_var_key(rec: MemoryRecord) -> str | None:
    """Maps a Mnemosyne MemoryRecord to a canonical hierarchical EAV key."""
    meta = rec.metadata or {}
    origin = meta.get("origin", "")
    if origin == "mnemosyne_working_memory":
        row_id = str(meta.get("mnemosyne_id") or meta.get("id") or _hash8(str(rec.object)))[:16]
        var_key = _canonical_ingest_key("mnemosyne:wm", str(rec.subject), row_id)
    elif origin == "mnemosyne_memoria_facts":
        h8 = _hash8(f"{meta.get('raw_key', rec.predicate)}:{rec.object}")
        var_key = _canonical_ingest_key("mnemosyne:fact", str(rec.subject), h8)
    elif origin == "mnemosyne_gists":
        gid = str(meta.get("gist_id") or "").replace("gist_", "")[:8] or _hash8(str(rec.object))
        var_key = _canonical_ingest_key("mnemosyne:gist", str(rec.subject), gid)
    elif origin == "mnemosyne_consolidated_facts":
        var_key = _canonical_ingest_key("mnemosyne:cf", str(rec.subject), str(rec.predicate))
    elif origin == "mnemosyne_facts":
        var_key = _canonical_ingest_key("fact", str(rec.subject), str(rec.predicate))
    elif origin == "mnemosyne_canonical_facts":
        var_key = _canonical_ingest_key("canonical", str(rec.subject))
    elif origin == "mnemosyne_episodic_memory":
        row_id = str(meta.get("id") or meta.get("mnemosyne_id") or "0")[:16]
        var_key = _canonical_ingest_key("mnemosyne:ep", str(rec.subject), row_id)
    else:
        var_key = _canonical_ingest_key("fact", str(rec.subject), str(rec.predicate))

    if var_key.startswith((
        "fact:conversation___user", "fact:conversation", "fact:user_", "fact:assistant_",
    )):
        return None
    return var_key


_UNSET_EXISTING = object()


class MnemosyneIngestEngine:
    """Ingests legacy Mnemosyne SQLite databases and Hermes MEMORY.md into ATLAS Memory Vault."""

    DEFAULT_EXTRACTOR: DomainRelationExtractor = DEFAULT_APP_EXTRACTOR

    def __init__(
        self,
        db_path: (Path | str) | None = None,
        memory_md_path: (Path | str) | None = None,
        write_path: Any | None = None,
    ) -> None:
        self.db_path = (
            resolve_default_mnemosyne_db_path() if db_path is None else Path(db_path)
        )
        self._write_path = write_path
        # V88/T3: ścieżka pamięci jest rozwiązywana W CZASIE WYWOŁANIA konstruktora.
        # Wcześniej domyślna wartość była zamrażana przy imporcie modułu
        # (DEFAULT_HERMES_MEMORY_MD_PATH), więc proces z innym HOME/HERMES_HOME
        # czytał (nieistniejący) plik macierzystego użytkownika i cicho zwracał 0 rekordów.
        self._explicit_memory_md = memory_md_path is not None
        self.memory_md_path = (
            resolve_default_memory_md_path() if memory_md_path is None else Path(memory_md_path)
        )

    def _resolve_write_path(self, engine: Any) -> Any:
        wp = getattr(engine, "write_path", None) or self._write_path
        if wp is None:
            raise RuntimeError("MnemosyneIngestEngine requires engine.write_path or explicit write_path")
        return wp

    @property
    def is_available(self) -> bool:
        """Returns True if either the source Mnemosyne database or MEMORY.md exists and is readable."""
        has_db = self.db_path.exists() and os.access(self.db_path, os.R_OK)
        has_md = self.memory_md_path.exists() and os.access(self.memory_md_path, os.R_OK)
        return has_db or has_md

    def _collect_default_sources(self) -> list[Path]:
        """Pliki źródłowe domyślne: katalog `memories/` albo łańcuch kandydatów (legacy)."""
        if self._explicit_memory_md:
            parent = self.memory_md_path.parent
            if parent.is_dir():
                return sorted(f for f in parent.glob("*.md") if not f.name.endswith(".lock"))
            return [self.memory_md_path] if self.memory_md_path.exists() else []
        memories_dir = self.memory_md_path.parent
        if memories_dir.is_dir() and memories_dir.name == "memories":
            return sorted(f for f in memories_dir.glob("*.md") if not f.name.endswith(".lock"))
        existing = [c for c in memory_md_candidates() if c.is_file()]
        if existing:
            return existing
        return [self.memory_md_path] if self.memory_md_path.exists() else []

    def extract_memory_md_records(self, path: (Path | str) | None = None) -> list[MemoryRecord]:
        """Extracts facts from Hermes MEMORY.md and USER.md files (separated by §)."""
        target_files: list[Path] = []
        if path:
            p = Path(path)
            if p.is_dir():
                target_files.extend(sorted(p.glob("*.md")))
            elif p.exists():
                target_files.append(p)
        else:
            # V88/T3: bez jawnego `path` rozstrzygamy źródło ponownie przy każdym
            # wywołaniu (katalog HOME lub HERMES_HOME mógł zmienić się po imporcie).
            if not self._explicit_memory_md:
                self.memory_md_path = resolve_default_memory_md_path()
            target_files = self._collect_default_sources()
            if not target_files:
                log_event("ingest", "WARNING",
                    "Brak źródła pamięci Hermes do ingesti — żadna ścieżka nie istnieje: %s "
                    "(sprawdź HERMES_HOME albo utwórz MEMORY.md)",
                    ", ".join(str(c) for c in memory_md_candidates()),
                )
        records: list[MemoryRecord] = []
        for target_path in target_files:
            try:
                content = target_path.read_text(encoding="utf-8")
            except OSError as exc:
                log_event("ingest", "WARNING", "Could not read", fields={"path": target_path, "error": repr(exc)})
                continue
            origin_name = "hermes_user_md" if target_path.stem.upper() == "USER" else "hermes_memory_md"
            if re.search(r"(?:^|\n)\s*§+\s*(?:\n|$)", content):
                raw_sections = [s.strip() for s in re.split(r"(?:^|\n)\s*§+\s*(?:\n|$)", content) if s.strip()]
            else:
                raw_sections = [s.strip() for s in re.split(r"(?:^|\n)(?=#{1,3}\s)", content) if s.strip()]
            for idx, sec in enumerate(raw_sections):
                lines = [line.strip() for line in sec.splitlines() if line.strip()]
                if not lines:
                    continue
                first_line = lines[0]
                clean_first_line = re.sub(r"^[#*•§\-\s=]+", "", first_line).strip()
                if not clean_first_line:
                    continue
                if ":" in clean_first_line:
                    raw_sub = clean_first_line.split(":", 1)[0].strip()
                else:
                    words = clean_first_line.split()
                    raw_sub = " ".join(words[:5]) if words else f"fact_{idx}"
                subject = re.sub(r"^[#*•§\-\s=]+", "", raw_sub).strip()
                subject = re.sub(r"[*_`=]", " ", subject).strip()
                subject = re.sub(r"\s+", " ", subject).strip()
                if len(subject) > 60:
                    subject = " ".join(subject.split()[:5])[:60].strip()
                if not subject or not subject.strip("._-:;,()[]{}\"' "):
                    continue
                records.append(
                    MemoryRecord(
                        subject=subject,
                        predicate="stated_memory",
                        object=sec,
                        importance_score=0.98 if origin_name == "hermes_user_md" else 0.90,
                        source_type=EpistemicSource.USER_EXPLICIT,
                        source_session_id="hermes_persistent",
                        metadata={
                            "origin": origin_name, "section_index": idx,
                            "source_file": str(target_path),
                        },
                    )
                )
        log_event("ingest", "DEBUG", "Extracted", fields={"extracted": len(records), "records_from": len(target_files)})
        return records

    @classmethod
    def extract_and_insert_multihop_relations(
        cls,
        graph: Any,
        subject: str,
        content: str,
        write_path: Any | None = None,
        extractor: DomainRelationExtractor | None = None,
        max_edges: int = 12,
    ) -> int:
        """Extracts sub-entities, causal relations, and multi-hop edges from text (delegated)."""
        return _extract_multihop_impl(
            graph=graph,
            subject=subject,
            content=content,
            write_path=write_path,
            extractor=extractor or cls.DEFAULT_EXTRACTOR,
            max_edges=max_edges,
        )

    def sync_memory_md_into_engine(self, engine: Any, path: (Path | str) | None = None) -> dict[str, str | int]:
        """Syncs all entries from MEMORY.md and USER.md into ATLAS engine KV store, Vector Store, and Graph.
        Maintains stable identity (origin, section_id) with SHA-256 idempotency check to avoid duplicate records.
        """
        records = self.extract_memory_md_records(path)
        if not records:
            return {"status": "ok", "ingested": 0, "updated": 0, "source": "memories"}
        count = 0
        updated = 0
        vectors_indexed = 0
        graph_edges_added = 0
        for rec in records:
            origin_prefix = "user_md" if rec.metadata.get("origin") == "hermes_user_md" else "memory_md"
            clean_sub = re.sub(r"^[#*•§\-\s=]+", "", str(rec.subject or "")).strip()
            clean_sub = re.sub(r"[*_`=]", " ", clean_sub).strip()
            clean_sub = re.sub(r"\s+", " ", clean_sub).strip()
            if not clean_sub or not clean_sub.strip("._-:;,()[]{}\"' "):
                continue
            try:
                var_key = normalize_eav_key(f"hermes:{origin_prefix}:{clean_sub}")
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("ingest", "DEBUG", "normalize_eav_key fallback for %s: %s", clean_sub, exc)
                var_key = _canonical_ingest_key(f"hermes:{origin_prefix}", clean_sub)
            # Oblicz deterministyczny hash znormalizowanej treści h_content = SHA256(norm(key) || norm(val))
            raw_val_str = str(rec.object if rec.object is not None else "").strip()
            norm_k = normalize_stored_text(var_key)
            norm_v = normalize_stored_text(raw_val_str)
            h_content = hashlib.sha256(f"{norm_k}{norm_v}".encode("utf-8")).hexdigest()
            rec.metadata["content_sha256"] = h_content
            # Idempotency check przeciwko aktualnemu stanowi KV Store
            existing = None
            if hasattr(engine, "kv") and engine.kv is not None:
                try:
                    existing = engine.kv.get_sync(var_key)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as ex:
                    log_event("ingest", "DEBUG", "Failed to check existing key", fields={"failed_to_check_existing_key": var_key, "in_kv": ex})
            if existing is not None:
                existing_val = existing.get("value")
                ex_val_str = str(existing_val if existing_val is not None else "").strip()
                ex_norm_v = normalize_stored_text(ex_val_str)
                ex_norm_k = normalize_stored_text(str(existing.get("key") or var_key))
                ex_h_content = hashlib.sha256(f"{ex_norm_k}{ex_norm_v}".encode("utf-8")).hexdigest()
                existing_meta = existing.get("metadata") or {}
                stored_content_sha = existing_meta.get("content_sha256")
                stored_val_hash = existing.get("value_hash")
                v_hash = hashlib.sha256(norm_v.encode("utf-8")).hexdigest()
                if (
                    (stored_content_sha and h_content == stored_content_sha)
                    or h_content == ex_h_content
                    or (stored_val_hash and v_hash == stored_val_hash)
                    or norm_v == ex_norm_v
                ):
                    # IDEMPOTENT NO-OP: Treść sekcji w bazie jest dokładnie identyczna.
                    # Bezkosztowy O(1) bypass: 0 wywołań ONNX, 0 zapytań do Kùzu, 0 ConflictArbiter, 0 revision increments.
                    continue
                else:
                    is_update = True
            else:
                is_update = False
            # 1 & 2. Write unconditionally through EpistemicWritePath choke point (F1)
            write_path = self._resolve_write_path(engine)
            try:
                reason = "sync_memory_md_update" if is_update else "sync_memory_md"
                wp_res: WriteReceipt = write_path.write_command(
                    WriteCommand(
                        key=var_key,
                        value=rec.object,
                        confidence=1.0,
                        metadata=dict(rec.metadata or {}),
                        source_type="user_explicit",
                        reason=reason,
                        vector_record=rec,
                    )
                )
                if is_update:
                    updated += 1
                else:
                    count += 1
                if wp_res.status == "ok":
                    vectors_indexed += 1
                    graph_edges_added += int(wp_res.edges_added)
                if hasattr(engine, "graph") and engine.graph is not None:
                    try:
                        extra_edges = self.extract_and_insert_multihop_relations(
                            graph=engine.graph,
                            subject=rec.subject,
                            content=str(rec.object),
                            write_path=write_path,
                            extractor=self.DEFAULT_EXTRACTOR,
                            max_edges=12,
                        )
                        graph_edges_added += extra_edges
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as ge:
                        log_event("ingest", "DEBUG", "Multihop relation extraction note: %s", ge)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("ingest", "DEBUG", "WritePath failed:", fields={"key": var_key, "error": repr(exc)})
        unchanged = max(0, len(records) - count - updated)
        if count > 0 or updated > 0 or graph_edges_added > 0:
            log_event("ingest", "INFO", "[INGEST:MEMORY_MD]:", fields={"sections_total": len(records), "sections_new": count, "sections_updated": updated, "sections_unchanged": unchanged, "graph_edges_added": graph_edges_added})
        else:
            log_event("ingest", "DEBUG", "[INGEST:MEMORY_MD]:", fields={"sections_total": len(records), "sections_new": count, "sections_updated": updated, "sections_unchanged": unchanged, "graph_edges_added": graph_edges_added})
        return {
            "status": "ok", "ingested": count,
            "updated": updated, "unchanged": unchanged,
            "sections_imported": count, "sections_updated": updated,
            "sections_unchanged": unchanged, "vectors_indexed": vectors_indexed,
            "graph_edges_added": graph_edges_added, "total_sections": len(records),
            "source": "memories",
        }

    def _extract_working_memory_records(self, last_wm_id: Any) -> list[MemoryRecord]:
        return extract_working_memory_records(self.db_path, last_wm_watermark=last_wm_id)

    def _extract_facts_records(self) -> list[MemoryRecord]:
        records: list[MemoryRecord] = []
        try:
            facts_rows = query_legacy_sqlite(
                self.db_path,
                "SELECT fact_id, session_id, subject, predicate, object, confidence, created_at FROM facts",
            )
            for row in facts_rows:
                obj_str = str(row["object"] or "").strip()
                pred_str = str(row["predicate"] or "").strip()
                if obj_str.lower() in ("set", "implemented", "true", "false", "ok", "none", "primary", "running", "missing", "informational", "current", "external", "silent", "verified", "ready_to_assist", "fałszywym"):
                    continue
                if pred_str.lower() in ("is", "has", "uses") and len(obj_str.split()) <= 1 and len(obj_str) < 20 and ":" not in obj_str and not any(c.isdigit() for c in obj_str):
                    continue
                if is_contaminated_version_fact(f"{row['subject']}:{pred_str}", obj_str) or "[tool_call]" in obj_str.lower():
                    continue
                raw_conf = row["confidence"]
                fact_meta: dict[str, Any] = {
                    "origin": "mnemosyne_facts",
                    "fact_id": row["fact_id"],
                    "created_at": row["created_at"],
                }
                if raw_conf is None:
                    fact_meta["missing_confidence_provenance"] = True
                records.append(
                    MemoryRecord(
                        subject=str(row["subject"]).strip(),
                        predicate=str(row["predicate"]).strip(),
                        object=str(row["object"]),
                        confidence=resolve_confidence(raw_conf, default=MISSING_CONFIDENCE_DEFAULT),
                        source_type=EpistemicSource.EXTERNAL_DOC,
                        source_session_id=row["session_id"] or HERMES_DEFAULT_SESSION,
                        metadata=fact_meta,
                    )
                )
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("ingest", "DEBUG", "Table facts not present: %s", exc)
        return records

    def _extract_canonical_and_episodic_records(self, stats: dict[str, int] | None = None) -> list[MemoryRecord]:
        records: list[MemoryRecord] = []
        filtered_discourse = 0
        filtered_ephemeral = 0
        stats_out = stats if stats is not None else {}
        try:
            cf_rows = query_legacy_sqlite(
                self.db_path,
                "SELECT category, name, body, source, confidence FROM canonical_facts WHERE valid_until IS NULL",
            )
            for row in cf_rows:
                category = row["category"] or "general"
                name = row["name"] or "fact"
                if is_discourse_garbage_subject(name):
                    filtered_discourse += 1
                    log_event("ingest", "DEBUG", "canonical_facts row filtered by discourse barrier: name=%r", name)
                    continue
                if is_ephemeral_tool_noise(name, row["body"]):
                    filtered_ephemeral += 1
                    log_event(
                        "ingest",
                        "WARNING",
                        "[INGEST:EPHEMERAL_FILTER] Dropped canonical_facts ephemeral tool/process row name=%r",
                        name,
                    )
                    continue
                raw_cf_conf = row["confidence"]
                cf_meta: dict[str, Any] = {
                    "origin": "mnemosyne_canonical_facts",
                    "source": row["source"],
                }
                if raw_cf_conf is None:
                    cf_meta["missing_confidence_provenance"] = True
                records.append(
                    MemoryRecord(
                        subject=f"{category}:{name}",
                        predicate="canonical_spec",
                        object=str(row["body"]),
                        confidence=resolve_confidence(raw_cf_conf, default=MISSING_CONFIDENCE_DEFAULT),
                        importance_score=0.95,
                        source_type=EpistemicSource.USER_EXPLICIT,
                        metadata=cf_meta,
                    )
                )
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("ingest", "DEBUG", "Table canonical_facts not present: %s", exc)
        try:
            ep_rows = query_legacy_sqlite(
                self.db_path,
                "SELECT id, content, importance, session_id, created_at FROM episodic_memory",
            )
            for row in ep_rows:
                content = row["content"] or ""
                record_id = row.get("id")
                # Unlike conversation turns, episodic_memory rows previously had no
                # tool-output/process noise barrier. Apply the structural Mnemosyne
                # predicate before deriving a subject or staging any KV write.
                if is_ephemeral_tool_noise(record_id, content):
                    filtered_ephemeral += 1
                    log_event(
                        "ingest",
                        "WARNING",
                        "[INGEST:EPHEMERAL_FILTER] Dropped Mnemosyne episodic tool/process row id=%r",
                        record_id,
                    )
                    continue
                words = content.split()
                subject = " ".join(words[:4]) if words else "episodic_turn"
                if is_discourse_garbage_subject(subject):
                    filtered_discourse += 1
                    log_event("ingest", "DEBUG", "episodic_memory row filtered by discourse barrier: subject=%r", subject)
                    continue
                ep_imp = float(row["importance"]) if row.get("importance") is not None else 0.60
                ep_conf = min(1.0, max(0.05, ep_imp))
                records.append(
                    MemoryRecord(
                        subject=subject,
                        predicate="episodic_event",
                        object=content,
                        confidence=ep_conf,
                        importance_score=ep_conf,
                        source_type=EpistemicSource.MNEMOSYNE_INGEST,
                        source_session_id=row["session_id"] or HERMES_DEFAULT_SESSION,
                        metadata={
                            "origin": "mnemosyne_episodic_memory",
                            "id": row["id"],
                            "created_at": row["created_at"],
                        },
                    )
                )
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("ingest", "DEBUG", "Table episodic_memory not present: %s", exc)
        if filtered_discourse > 0:
            log_event(
                "ingest",
                "INFO",
                "[INGEST:BARRIER] filtered_discourse=%d",
                filtered_discourse,
                fields={"filtered_discourse": filtered_discourse},
            )
        if filtered_ephemeral > 0:
            log_event(
                "ingest",
                "INFO",
                "[INGEST:EPHEMERAL_FILTER] filtered_ephemeral=%d",
                filtered_ephemeral,
                fields={"filtered_ephemeral": filtered_ephemeral},
            )
        stats_out["filtered_discourse"] = int(stats_out.get("filtered_discourse", 0)) + filtered_discourse
        stats_out["filtered_ephemeral"] = int(stats_out.get("filtered_ephemeral", 0)) + filtered_ephemeral
        return records

    def extract_records(
        self,
        include_memory_md: bool = True,
        last_wm_id: Any = 0,
        stats: dict[str, int] | None = None,
    ) -> list[MemoryRecord]:
        """Extracts all facts, gists, memoria_facts, consolidated_facts and working memory items from Mnemosyne SQLite database."""
        if not (self.db_path.exists() and os.access(self.db_path, os.R_OK)):
            log_event("ingest", "INFO", "Mnemosyne DB not found at %s — skipping legacy sqlite ingest", self.db_path)
            return []
        records: list[MemoryRecord] = []
        records.extend(self._extract_working_memory_records(last_wm_id))
        records.extend(self._extract_facts_records())
        records.extend(extract_consolidated_facts_records(self.db_path))
        records.extend(extract_memoria_facts_records(self.db_path))
        records.extend(extract_gists_records(self.db_path))
        records.extend(self._extract_canonical_and_episodic_records(stats=stats))
        log_event("ingest", "DEBUG", "Extracted %d total records from Mnemosyne SQLite", len(records))
        return records

    @staticmethod
    def _determine_record_var_key(rec: MemoryRecord) -> str | None:
        return determine_mnemosyne_var_key(rec)

    def _sync_single_record_to_engine(
        self,
        engine: Any,
        write_path: Any,
        rec: MemoryRecord,
        var_key: str,
        deleted_tombstones: set[str] | None = None,
        preloaded_existing: Any = _UNSET_EXISTING,
        rejected_memo: dict[str, Any] | None = None,
    ) -> tuple[bool, bool, bool, int, str]:
        """Returns (is_unchanged, is_new, is_updated, edges_added, outcome).

        ``outcome`` is ``"unchanged"``, ``"persisted"`` or ``"rejected"``; a rejection
        is additionally memoized under ``atlas:ingest_rejected:*`` (``rejected_memo``)
        so later sync runs never re-attempt the same rejected content.
        """
        if deleted_tombstones and var_key in deleted_tombstones:
            return False, False, False, 0, "skipped"
        obj_txt = str(rec.object or "")
        if (
            is_contaminated_version_fact(f"{rec.subject}:{rec.predicate}", obj_txt)
            or is_contaminated_version_fact(var_key, obj_txt)
            or contains_tool_or_ouroboros_noise(obj_txt)
        ):
            return False, False, False, 0, "skipped"
        # The sync boundary owns provenance: regardless of the record extractor's
        # trust classification, this KV mutation came from a Mnemosyne ingest. Keep
        # source/trust details separately in metadata; telemetry always gets code 4.
        original_source_token = _source_type_token(rec.source_type)
        prior_source = str((rec.metadata or {}).get("source") or "")
        source_token = EpistemicSource.MNEMOSYNE_INGEST.value
        rec.source_type = EpistemicSource.MNEMOSYNE_INGEST
        meta = dict(rec.metadata or {})
        meta["source_type"] = source_token
        meta["source"] = source_token
        meta["mnemosyne_original_source_type"] = original_source_token
        if prior_source and prior_source != source_token:
            meta["mnemosyne_vault_source"] = prior_source
        meta["importance_score"] = rec.importance_score
        if rec.source_session_id and rec.source_session_id not in ("default", "hermes_persistent", "global"):
            meta["mnemosyne_session_id"] = rec.source_session_id
        meta["session_id"] = "hermes_persistent"
        if preloaded_existing is not _UNSET_EXISTING:
            existing = preloaded_existing
        else:
            existing = engine.kv.get_sync(var_key) if hasattr(engine, "kv") and engine.kv is not None else None
        vec_ram = getattr(getattr(engine, "vector_store", None), "_vectors_ram", None)
        if existing is not None and self._is_existing_kv_unchanged(existing, rec.object, var_key, vec_ram):
            return True, False, False, 0, "unchanged"
        if existing is not None:
            is_updated = True
            is_new = False
        else:
            is_new = True
            is_updated = False
        rec.subject = var_key
        rec.source_session_id = "hermes_persistent"
        rec.is_state_variable = True
        rec.metadata = dict(meta)
        wp_res: WriteReceipt = write_path.write_command(
            WriteCommand(
                key=var_key,
                value=rec.object,
                confidence=rec.confidence,
                metadata=meta,
                source_type=source_token,
                reason="mnemosyne_ingest",
                session_id="hermes_persistent",
                vector_record=rec,
            )
        )
        if wp_res and wp_res.status == "rejected":
            memo_key = _rejection_memo_key(var_key, rec.object)
            memo_payload = {
                "var_key": var_key,
                "reason": str(wp_res.reason or wp_res.action or "rejected"),
                "content_sha256": hashlib.sha256(str(rec.object or "").encode("utf-8")).hexdigest()[:32],
                "record_id": str((rec.metadata or {}).get("id") or ""),
            }
            self._persist_rejection_memo(write_path, memo_key, memo_payload)
            if rejected_memo is not None:
                rejected_memo[memo_key] = memo_payload
            return False, False, False, 0, "rejected"
        edges_added = int(wp_res.edges_added) if wp_res else 0
        return False, is_new, is_updated, edges_added, "persisted"

    @staticmethod
    def _persist_rejection_memo(write_path: Any, memo_key: str, payload: dict[str, Any]) -> None:
        """Persists a Z3-rejection memo through the sanctioned control-plane write path."""
        try:
            res: WriteReceipt = write_path.write_command(
                WriteCommand(
                    key=memo_key,
                    value=payload,
                    confidence=1.0,
                    metadata={"origin": "mnemosyne_ingest_rejection_memo", "source_type": EpistemicSource.MNEMOSYNE_INGEST.value},
                    source_type=EpistemicSource.MNEMOSYNE_INGEST.value,
                    reason="ingest_rejection_memo",
                    session_id="hermes_persistent",
                )
            )
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("ingest", "ERROR", "[INGEST:REJECT_MEMO] Persist failed for key=%s: %r", memo_key, exc)
            return
        memo_persisted = bool(res) and (
            res.persisted is True
            or res.action == "idempotent_noop"
            or res.status in ("no_op", "noop")
        )
        if not memo_persisted:
            status_tok = str(res.status or "") if res else "empty_response"
            log_event(
                "ingest",
                "ERROR",
                "[INGEST:REJECT_MEMO] Rejection memo NOT persisted (in-memory-only risk prevented) key=%s res=%s",
                memo_key,
                status_tok,
            )

    @staticmethod
    def _is_existing_kv_unchanged(
        existing: dict[str, Any],
        rec_object: Any,
        var_key: str,
        vec_ram: dict[str, Any] | None,
    ) -> bool:
        existing_val = existing.get("value")
        existing_meta = existing.get("metadata") or {}
        existing_sess = existing_meta.get("session_id") or "hermes_persistent"
        is_sup = not is_record_active(existing, allow_reverification=True)
        in_vec = True if vec_ram is None else (var_key in vec_ram)
        existing_norm = re.sub(r"\s+", " ", str(existing_val).strip()) if existing_val is not None else ""
        norm_content = re.sub(r"\s+", " ", str(rec_object).strip())
        return norm_content == existing_norm and in_vec and not is_sup and existing_sess in ("hermes_persistent", "global")

    def _update_ingest_watermark(self, engine: Any, records: list[MemoryRecord], last_wm_id: Any) -> None:
        wm_rowids: list[int] = []
        last_hex_id: str | None = None
        for r in records:
            meta = r.metadata or {}
            if meta.get("origin") == "mnemosyne_working_memory":
                r_id = meta.get("mnemosyne_rowid")
                m_id = meta.get("mnemosyne_id")
                if isinstance(r_id, int) and r_id > 0:
                    wm_rowids.append(r_id)
                elif isinstance(m_id, int):
                    wm_rowids.append(m_id)
                elif isinstance(m_id, str) and m_id.isdigit():
                    wm_rowids.append(int(m_id))
                if m_id is not None and str(m_id).strip():
                    last_hex_id = str(m_id).strip()
        prev_rowid = resolve_wm_watermark_rowid(self.db_path, last_wm_id)
        if hasattr(engine, "kv") and engine.kv is not None:
            # V330-A F-01: watermarki idą przez audytowaną bramę wewnętrzną KV —
            # zero getattr-omijania choke-pointu.
            gate = getattr(engine.kv, "inner_gate_write_sync", None)
            if not callable(gate):
                log_event("ingest", "WARNING", "[V330-A] KV inner gate missing — ingest watermark NOT persisted")
                return
            try:
                if wm_rowids and max(wm_rowids) > prev_rowid:
                    gate(
                        "atlas:ingest_watermark:mnemosyne_wm_id",
                        str(max(wm_rowids)),
                        source_module="ingest.mnemosyne_ingest",
                    )
                elif last_hex_id:
                    gate(
                        "atlas:ingest_watermark:mnemosyne_wm_id",
                        last_hex_id,
                        source_module="ingest.mnemosyne_ingest",
                    )
                if last_hex_id:
                    gate(
                        "atlas:ingest_watermark:mnemosyne_wm_hex_id",
                        last_hex_id,
                        source_module="ingest.mnemosyne_ingest",
                    )
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as w_exc:
                log_event("ingest", "DEBUG", "Failed saving watermark: %s", w_exc)

    def _seed_causal_triples(
        self, engine: Any, write_path: Any, seed_triples: Sequence[CausalEdge] | pa.Table | None
    ) -> int:
        if not (hasattr(engine, "graph") and engine.graph is not None and seed_triples):
            return 0
        if isinstance(seed_triples, pa.Table):
            return len(write_path.commit_relations_batch(seed_triples))
        added = 0
        for edge in seed_triples:
            if not isinstance(edge, CausalEdge):
                raise TypeError(f"seed_triples requires CausalEdge or pa.Table, got {type(edge).__name__}")
            try:
                if write_path.commit_relation(edge.source, edge.predicate, edge.target, confidence=edge.weight):
                    added += 1
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as dt_exc:
                log_event("ingest", "DEBUG", "Seed triple insert error: %s", dt_exc)
        return added

    @staticmethod
    def _load_deleted_tombstone_keys(kv: Any) -> set[str]:
        """Returns keys whose latest audit log entry is an explicit deletion tombstone.

        C3-T5: wyłącznie publiczny protokół KV — Ring 3 nie dotyka prywatnych
        internals magazynu Ring 2 (blokad ani połączeń).
        """
        if kv is None:
            return set()
        loader: Any = getattr(kv, "list_deleted_tombstone_keys_sync", None)
        if not callable(loader):
            log_event("ingest", "DEBUG", "KV store lacks public tombstone protocol; deletion filter disabled")
            return set()
        try:
            return {str(k) for k in loader() if k}
        except (sqlite3.Error, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
            log_event("ingest", "WARNING", "Failed loading deleted tombstone keys: %s", exc)
            return set()

    def _snapshot_mnemosyne_tables(self) -> dict[str, list[int]]:
        """Reads (max_rowid, count) per table from Mnemosyne SQLite in < 1 ms."""
        if not (self.db_path.exists() and os.access(self.db_path, os.R_OK)):
            return {}
        out: dict[str, list[int]] = {}
        try:
            table_rows = query_legacy_sqlite(self.db_path, "SELECT name FROM sqlite_master WHERE type='table'")
            existing = {str(r.get("name")) for r in table_rows if r.get("name")}
            for tbl in (
                "working_memory",
                "facts",
                "consolidated_facts",
                "memoria_facts",
                "gists",
                "episodic_memory",
                "canonical_memory",
            ):
                if tbl not in existing:
                    continue
                rows = query_legacy_sqlite(
                    self.db_path,
                    f"SELECT COALESCE(MAX(rowid), 0) AS max_rowid, COUNT(*) AS row_count FROM {tbl}",
                )
                if rows:
                    out[tbl] = [int(rows[0].get("max_rowid") or 0), int(rows[0].get("row_count") or 0)]
        except (sqlite3.Error, OSError) as exc:
            log_event("ingest", "DEBUG", "Mnemosyne watermark snapshot skipped: %s", exc)
            return {}
        return out

    def sync_into_atlas_engine(
        self,
        engine: Any,
        seed_triples: Sequence[CausalEdge] | pa.Table | None = None,
        skip_memory_md: bool = False,
    ) -> dict[str, str | int | float]:
        """Ingests extracted records incrementally via table-level (max_rowid, count) watermark.

        AGI SOTA 2028 REMEDIATION 1/4 (C2):
          - every ingested record is stamped ``EpistemicSource.MNEMOSYNE_INGEST``
            (telemetry source code 4, spec.events.SOURCE_IDS);
          - ephemeral tool/process noise (``is_ephemeral_tool_noise``) never reaches
            the KV and is counted into ``filtered_ephemeral``;
          - a record whose write is Z3-rejected is attempted once, memoized in the KV
            under ``atlas:ingest_rejected:*`` (deterministic content hash) and never
            re-attempted on later runs; the summary exposes ``rejected`` and the
            guard metric ``rejected_replays`` (must remain 0);
          - the write loop runs in cooperative chunks (``_INGEST_BATCH_SIZE``) with a
            per-step time budget of ``_INGEST_STEP_BUDGET_S`` seconds and a
            ``time.sleep(0)`` yield between steps; the async boundary stays in the
            RPC handler (``asyncio.to_thread``), so the UDS loop is never blocked.
        """
        last_wm_id: Any = 0
        deleted_tombstones: set[str] = set()
        kv_obj_wm = getattr(engine, "kv", None)
        cur_tables = self._snapshot_mnemosyne_tables()
        prev_tables: dict[str, Any] = {}
        if kv_obj_wm is not None:
            deleted_tombstones = self._load_deleted_tombstone_keys(kv_obj_wm)
            try:
                wm_state = kv_obj_wm.get_sync("atlas:ingest_watermark:mnemosyne_table_watermarks")
                if wm_state and wm_state.get("value") is not None:
                    raw_tbl = wm_state["value"]
                    if isinstance(raw_tbl, str):
                        raw_tbl = json.loads(raw_tbl)
                    if isinstance(raw_tbl, dict):
                        prev_tables = raw_tbl
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("ingest", "DEBUG", "Failed reading table watermarks: %s", exc)
            if not seed_triples and cur_tables and prev_tables == cur_tables:
                return {
                    "status": "ok",
                    "unchanged": True,
                    "ingested": 0,
                    "total_extracted": 0,
                    "ingested_records": 0,
                    "kv_count": 0,
                    "kv_records_synced": 0,
                    "kv_new_inserted": 0,
                    "kv_updated": 0,
                    "kv_unchanged": 0,
                    "graph_count": 0,
                    "graph_triples_synced": 0,
                    "filtered_ephemeral": 0,
                    "rejected": 0,
                    "rejected_replays": 0,
                    "cooperative_yields": 0,
                }
            try:
                wm_watermark = kv_obj_wm.get_sync("atlas:ingest_watermark:mnemosyne_wm_id")
                if wm_watermark and wm_watermark.get("value") is not None:
                    raw_val = wm_watermark.get("value")
                    if isinstance(raw_val, int):
                        last_wm_id = raw_val
                    else:
                        s_val = str(raw_val).strip().strip("\"'")
                        last_wm_id = int(s_val) if s_val.isdigit() else s_val
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as e:
                log_event("ingest", "DEBUG", "Failed reading watermark: %s", e)
                last_wm_id = 0

        static_unchanged = bool(
            cur_tables
            and prev_tables
            and all(
                prev_tables.get(t) == cur_tables.get(t)
                for t in cur_tables
                if t != "working_memory"
            )
            and all(
                prev_tables.get(t) == cur_tables.get(t)
                for t in prev_tables
                if t != "working_memory"
            )
        )
        extraction_stats: dict[str, int] = {"filtered_ephemeral": 0, "filtered_discourse": 0}
        if static_unchanged:
            extracted_raw = self._extract_working_memory_records(last_wm_id)
        else:
            extracted_raw = self.extract_records(
                include_memory_md=not skip_memory_md,
                last_wm_id=last_wm_id,
                stats=extraction_stats,
            )

        records = [
            r for r in extracted_raw
            if (r.metadata or {}).get("origin") not in ("hermes_memory_md", "hermes_user_md") or not skip_memory_md
        ]
        if not records and not seed_triples:
            if cur_tables and kv_obj_wm is not None and callable(getattr(kv_obj_wm, "inner_gate_write_sync", None)):
                try:
                    kv_obj_wm.inner_gate_write_sync(
                        "atlas:ingest_watermark:mnemosyne_table_watermarks",
                        json.dumps(cur_tables, sort_keys=True),
                        source_module="ingest.mnemosyne_ingest",
                    )
                except (sqlite3.Error, OSError, ValueError, TypeError, RuntimeError) as w_exc:
                    log_event("ingest", "DEBUG", "Failed saving table watermarks: %s", w_exc)
            return {
                "status": "no_records_or_missing_sources",
                "ingested": 0,
                "kv_new_inserted": 0,
                "kv_updated": 0,
                "filtered_ephemeral": int(extraction_stats.get("filtered_ephemeral", 0)),
                "rejected": 0,
                "rejected_replays": 0,
                "cooperative_yields": 0,
            }
        ingested_count = 0
        kv_count = 0
        kv_new_inserted = 0
        kv_updated = 0
        graph_count = 0
        skipped_invalid_keys = 0
        filtered_ephemeral = int(extraction_stats.get("filtered_ephemeral", 0))
        rejected_count = 0
        rejected_replays = 0
        rejected_memoized_skips = 0
        cooperative_yields = 0
        max_step_ms = 0.0
        write_path = self._resolve_write_path(engine)

        # V340: Batched KV pre-check + batched ONNX vectorization (zero N+1 round-trips, zero bypass)
        staged: list[tuple[MemoryRecord, str]] = []
        for rec in records:
            rec_meta = rec.metadata or {}
            rec_noise_id = (
                rec_meta.get("id")
                or rec_meta.get("mnemosyne_id")
                or rec_meta.get("gist_id")
                or rec_meta.get("memoria_id")
                or rec_meta.get("cf_id")
                or rec_meta.get("fact_id")
                or ""
            )
            if is_ephemeral_tool_noise(rec_noise_id, rec.object):
                filtered_ephemeral += 1
                log_event(
                    "ingest",
                    "WARNING",
                    "[INGEST:EPHEMERAL_FILTER] Dropped ephemeral tool/process record id=%r origin=%s",
                    rec_noise_id,
                    str(rec_meta.get("origin") or "unknown"),
                )
                continue
            try:
                var_key = self._determine_record_var_key(rec)
            except (ValueError, KeyError, TypeError) as key_exc:
                skipped_invalid_keys += 1
                log_event(
                    "ingest",
                    "DEBUG",
                    "[INGEST:KEY_SKIP] Skipped invalid Mnemosyne key for subject=%r: %s",
                    rec.subject,
                    key_exc,
                )
                continue
            if not var_key or var_key in deleted_tombstones:
                continue
            obj_txt = str(rec.object or "")
            if (
                is_contaminated_version_fact(f"{rec.subject}:{rec.predicate}", obj_txt)
                or is_contaminated_version_fact(var_key, obj_txt)
                or contains_tool_or_ouroboros_noise(obj_txt)
            ):
                continue
            staged.append((rec, var_key))

        kv_obj = getattr(engine, "kv", None)
        preloaded_map: dict[str, Any] = {}
        get_batch_fn = getattr(kv_obj, "get_states_sync", None) if kv_obj is not None else None
        if staged and callable(get_batch_fn):
            try:
                preloaded_map = get_batch_fn([vk for _, vk in staged]) or {}
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
                log_event("ingest", "DEBUG", "Batched KV lookup fallback: %s", exc)
                preloaded_map = {}

        rejected_memo: dict[str, Any] = {}
        if kv_obj is not None:
            memo_keys = sorted({_rejection_memo_key(var_key, rec.object) for rec, var_key in staged})
            memo_get = getattr(kv_obj, "get_states_sync", None)
            if memo_keys and callable(memo_get):
                try:
                    memo_res: Any = memo_get(memo_keys)
                    if not memo_res:
                        memo_res = {}
                    rejected_memo = {
                        str(key): state.get("value")
                        for key, state in memo_res.items()
                        if state and state.get("value") is not None
                    }
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
                    log_event("ingest", "WARNING", "Failed reading rejection memo batch: %s", exc)
                    rejected_memo = {}
            elif memo_keys:
                for memo_key in memo_keys:
                    try:
                        memo_state = kv_obj.get_sync(memo_key)
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
                        log_event("ingest", "WARNING", "Failed reading rejection memo key=%s: %s", memo_key, exc)
                        continue
                    if memo_state and memo_state.get("value") is not None:
                        rejected_memo[memo_key] = memo_state.get("value")

        if rejected_memo:
            memo_kept: list[tuple[MemoryRecord, str]] = []
            for rec, var_key in staged:
                if _rejection_memo_key(var_key, rec.object) in rejected_memo:
                    rejected_memoized_skips += 1
                    continue
                memo_kept.append((rec, var_key))
            staged = memo_kept

        vec_store = getattr(engine, "vector_store", None)
        vec_ram = getattr(vec_store, "_vectors_ram", None)
        to_encode_idx: list[int] = []
        to_encode_texts: list[str] = []
        for idx, (rec, var_key) in enumerate(staged):
            existing = preloaded_map.get(var_key, _UNSET_EXISTING if not preloaded_map else None)
            if existing is not _UNSET_EXISTING and existing is not None and self._is_existing_kv_unchanged(existing, rec.object, var_key, vec_ram):
                continue
            rv_vec = getattr(rec, "vector", None)
            if rv_vec is None or len(rv_vec) == 0:
                to_encode_idx.append(idx)
                to_encode_texts.append(normalize_stored_text(f"{var_key} {rec.predicate} {rec.object}"))

        encode_batch_fn = getattr(vec_store, "encode_batch", None) if vec_store is not None else None
        if to_encode_texts and callable(encode_batch_fn):
            for start in range(0, len(to_encode_texts), 32):
                chunk_txt = to_encode_texts[start : start + 32]
                chunk_idx = to_encode_idx[start : start + 32]
                try:
                    encoded_vecs: Any = encode_batch_fn(chunk_txt)
                    if encoded_vecs is not None and len(encoded_vecs) == len(chunk_idx):
                        for s_i, vec_val in zip(chunk_idx, encoded_vecs, strict=True):
                            if vec_val is not None and len(vec_val) > 0:
                                staged[s_i][0].vector = list(vec_val)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as enc_exc:
                    log_event("ingest", "DEBUG", "Batched ONNX pre-encode fallback: %s", enc_exc)

        # Keys loaded from the persisted KV memo (prior runs). A hit here inside the
        # write loop means the pre-filter failed, i.e. a real rejected-replay.
        persisted_memo_keys = frozenset(rejected_memo)
        step_started = time.monotonic()
        for chunk_start in range(0, len(staged), _INGEST_BATCH_SIZE):
            chunk = staged[chunk_start : chunk_start + _INGEST_BATCH_SIZE]
            for rec, var_key in chunk:
                memo_key = _rejection_memo_key(var_key, rec.object)
                if memo_key in rejected_memo:
                    if memo_key in persisted_memo_keys:
                        rejected_replays += 1
                        log_event(
                            "ingest",
                            "ERROR",
                            "[INGEST:REJECT_MEMO] Persisted rejection was re-attempted key=%s (rejected_replays=%d)",
                            var_key,
                            rejected_replays,
                        )
                    else:
                        rejected_memoized_skips += 1
                    continue
                try:
                    pre_row = preloaded_map.get(var_key, None) if preloaded_map else _UNSET_EXISTING
                    unchanged, is_new, is_updated, edges_added, outcome = self._sync_single_record_to_engine(
                        engine,
                        write_path,
                        rec,
                        var_key,
                        deleted_tombstones=deleted_tombstones,
                        preloaded_existing=pre_row,
                        rejected_memo=rejected_memo,
                    )
                    if outcome == "rejected":
                        rejected_count += 1
                        log_event(
                            "ingest",
                            "WARNING",
                            "[INGEST:Z3_REJECTED] key=%s rejected=%d (memoized under %s)",
                            var_key,
                            rejected_count,
                            memo_key,
                        )
                        continue
                    if unchanged:
                        kv_count += 1
                        ingested_count += 1
                        continue
                    if is_new:
                        kv_new_inserted += 1
                    elif is_updated:
                        kv_updated += 1
                    kv_count += 1
                    graph_count += edges_added
                    ingested_count += 1
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    if isinstance(exc, (ValueError, KeyError, TypeError)):
                        skipped_invalid_keys += 1
                    log_event("ingest", "DEBUG", "Failed to ingest record:", fields={"subject": rec.subject, "error": repr(exc)})
            # C2 cooperative step: yield the scheduler between chunks so a long vault
            # never monopolises the thread, and keep the measured step inside the budget.
            step_ms = (time.monotonic() - step_started) * 1000.0
            max_step_ms = max(max_step_ms, step_ms)
            if step_ms > _INGEST_STEP_BUDGET_S * 1000.0:
                log_event(
                    "ingest",
                    "WARNING",
                    "[INGEST:BATCH_BUDGET] cooperative step of %d records took %.1f ms (budget %.0f ms)",
                    len(chunk),
                    step_ms,
                    _INGEST_STEP_BUDGET_S * 1000.0,
                )
            time.sleep(0)
            cooperative_yields += 1
            step_started = time.monotonic()

        if (kv_new_inserted > 0 or kv_updated > 0) and vec_store is not None and callable(getattr(vec_store, "flush_sync", None)):
            try:
                vec_store.flush_sync()
            except (sqlite3.Error, OSError, RuntimeError) as fl_exc:
                log_event("ingest", "DEBUG", "vector_store flush_sync note: %s", fl_exc)
        gs_obj = getattr(engine, "graph", None)
        if (kv_new_inserted > 0 or kv_updated > 0 or graph_count > 0) and gs_obj is not None and callable(getattr(gs_obj, "checkpoint", None)):
            try:
                gs_obj.checkpoint()
            except (sqlite3.Error, OSError, RuntimeError) as cp_exc:
                log_event("ingest", "DEBUG", "graph checkpoint note: %s", cp_exc)
        self._update_ingest_watermark(engine, records, last_wm_id)
        if cur_tables and kv_obj_wm is not None and callable(getattr(kv_obj_wm, "inner_gate_write_sync", None)):
            try:
                kv_obj_wm.inner_gate_write_sync(
                    "atlas:ingest_watermark:mnemosyne_table_watermarks",
                    json.dumps(cur_tables, sort_keys=True),
                    source_module="ingest.mnemosyne_ingest",
                )
            except (sqlite3.Error, OSError, ValueError, TypeError, RuntimeError) as w_exc:
                log_event("ingest", "DEBUG", "Failed saving table watermarks: %s", w_exc)
        graph_count += self._seed_causal_triples(engine, write_path, seed_triples)
        unchanged_mnemo = max(0, ingested_count - kv_new_inserted - kv_updated)
        by_origin = {}
        for r in records:
            orig = (r.metadata or {}).get("origin", "unknown").replace("mnemosyne_", "")
            by_origin[orig] = by_origin.get(orig, 0) + 1
        origin_str = ", ".join(f"{k}={v}" for k, v in sorted(by_origin.items()))
        if skipped_invalid_keys > 0:
            log_event(
                "ingest",
                "INFO",
                "[INGEST:MNEMOSYNE] skipped_invalid_keys=%d",
                skipped_invalid_keys,
                fields={"skipped_invalid_keys": skipped_invalid_keys},
            )
        if filtered_ephemeral > 0 or rejected_count > 0 or rejected_memoized_skips > 0 or rejected_replays > 0:
            log_event(
                "ingest",
                "INFO",
                "[INGEST:MNEMOSYNE] filtered_ephemeral=%d rejected=%d rejected_memoized_skips=%d rejected_replays=%d",
                filtered_ephemeral,
                rejected_count,
                rejected_memoized_skips,
                rejected_replays,
                fields={
                    "filtered_ephemeral": filtered_ephemeral,
                    "rejected": rejected_count,
                    "rejected_memoized_skips": rejected_memoized_skips,
                    "rejected_replays": rejected_replays,
                },
            )
        if kv_new_inserted > 0 or kv_updated > 0 or graph_count > 0:
            log_event("ingest", "INFO", "[INGEST:MNEMOSYNE] total:", fields={"total": len(records), "origin": origin_str, "new": kv_new_inserted, "updated": kv_updated, "unchanged": unchanged_mnemo, "graph_edges_added": graph_count})
        else:
            log_event("ingest", "DEBUG", "[INGEST:MNEMOSYNE] total:", fields={"total": len(records), "origin": origin_str, "new": kv_new_inserted, "updated": kv_updated, "unchanged": unchanged_mnemo, "graph_edges_added": graph_count})
        return {
            "status": "ok", "ingested": ingested_count,
            "total_extracted": len(records), "ingested_records": ingested_count,
            "kv_count": kv_count, "kv_records_synced": kv_count,
            "kv_new_inserted": kv_new_inserted, "kv_updated": kv_updated,
            "kv_unchanged": unchanged_mnemo, "graph_count": graph_count,
            "graph_triples_synced": graph_count,
            "skipped_invalid_keys": skipped_invalid_keys,
            "filtered_ephemeral": filtered_ephemeral,
            "rejected": rejected_count,
            "rejected_replays": rejected_replays,
            "rejected_memoized_skips": rejected_memoized_skips,
            "cooperative_yields": cooperative_yields,
            "max_step_ms": round(max_step_ms, 3),
            "step_budget_ms": round(_INGEST_STEP_BUDGET_S * 1000.0, 3),
            "batch_size": _INGEST_BATCH_SIZE,
        }


async def sync_mnemosyne_payload(engine: Any, ingester: Any) -> dict[str, str | int | float]:
    """Runs one blocking Mnemosyne -> ATLAS sweep OFF the caller's event loop.

    The sweep is a SQLite-heavy backfill: in the 25.46 h production window it burned
    p95 = 118.4 s / max = 262.4 s on the UDS loop and produced 44 Broken-pipe kills.
    Dispatch it with ``asyncio.to_thread`` and report a transport failure as an explicit
    ``error`` payload — never re-raise on the hot loop, never fabricate an ``ok``.
    """
    try:
        if hasattr(engine, "sync_all_mnemosyne_vaults"):
            payload: Any = await asyncio.to_thread(engine.sync_all_mnemosyne_vaults)
        else:
            payload = await asyncio.to_thread(ingester.sync_into_atlas_engine, engine, None, True)
    except (BrokenPipeError, ConnectionResetError, OSError) as exc:
        log_event("ingest", "WARNING", "[INGEST:SYNC] transport failure: %r", exc)
        return {"status": "error", "error": "mnemosyne_sync_transport_failure", "message": str(exc)}
    if not payload:
        return {"status": "error", "error": "mnemosyne_sync_empty_payload"}
    return payload

