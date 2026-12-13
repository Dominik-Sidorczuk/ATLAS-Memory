"""Ring 2 (substrate): L1 HotBuffer, Session Tracker & Incremental Write-Wave Delta Queue."""
from __future__ import annotations

import inspect
import re
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import msgspec

from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import (
    EpistemicStatus,
    SleepCycleReceipt,
    WriteCommand,
    is_record_active,
    record_epistemic_status,
    stamp_epistemic_status,
)
from atlas_memory.spec.models import (
    HERMES_DEFAULT_SESSION,
    HERMES_GLOBAL_SESSION,
    HotBufferEntry,
    MemoryRecord,
    SpeechAct,
    classify_speech_act,
)
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.text import DomainProfileRegistry, normalize_eav_key

"""ATLAS L1 Working Memory: Hot Working Memory Buffer Policy (HotKVBuffer / HotBufferPolicy).

Manages active L1 working memory records within a dynamic recency window (TTL 900s),
enforcing session isolation, conversational churn filtering, deduplication,
and atomic supersession purging.
"""





def is_conversational_churn(key: str, content: str) -> bool:
    """Detects raw conversation turns, prompt markers, or tracebacks using speech act classification (V173)."""
    s_lower = key.lower()
    if s_lower.startswith(("fact:conversation___user", "fact:conversation", "conversation___user", "conversation:")):
        return True
    c_lower = str(content).lower()
    structural_markers = (
        "[user]",
        "[assistant]",
        "mission order",
        "### session",
        "traceback (most recent call last)",
        "conversation___user",
    )
    if any(ind in s_lower or ind in c_lower for ind in structural_markers):
        return True
    try:
        if classify_speech_act(key, "stated_memory", content) == SpeechAct.CONVERSATIONAL_TURN:
            return True
    except (KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        log_event("l1_working", "DEBUG", "Speech act check in is_conversational_churn error: %s", exc)
    return False


PERSISTENT_KEY_PREFIXES = (
    "fact:",
    "rule:",
    "preference:",
    "constraint:",
    "config:",
    "system:",
    "user:",
    "hermes:",
    "prompt-",
    "mnemosyne:",
)


_HotVal = str | int | float | bool | list[str] | dict[str, str | int | float | bool | list[str] | None] | None


def extract_effective_session(key: str, metadata: Mapping[str, _HotVal] | None = None) -> str | None:
    """Extracts session identifier from record key prefix or metadata fallback.

    Precedence order (v138):
    (1) Key prefix 'session:' or 'session_' (preserves full ID regex).
    (2) Persistent key prefixes (PERSISTENT_KEY_PREFIXES -> HERMES_GLOBAL_SESSION).
    (3) Metadata session fallback (session_id / source_session_id).
    (4) None.
    """
    k_lower = key.lower()

    if k_lower.startswith("session:"):
        parts = key.split(":", 2)
        if len(parts) >= 2 and parts[0].lower() == "session":
            return parts[1]
    elif k_lower.startswith("session_"):
        if ":" in key:
            return key[len("session_") :].split(":", 1)[0]
        m = re.match(r"^session_(\d{8}_\d{6}_[a-f0-9]+)", key, re.I)
        if m:
            return m.group(1)
        parts = key.split("_", 2)
        if len(parts) >= 3 and parts[0].lower() == "session":
            return parts[1]
        return key[len("session_") :]

    # V167: rekord trwały z jawną sesją w metadata jest PRYWATNY dla tej sesji.
    # Prefiks trwały nadaje 'global' tylko rekordom bez deklarowanej sesji;
    # wcześniej każdy user:/fact: był globalny i wyciekał między sesjami.
    meta = metadata or {}
    reach = str(meta.get("reach") or "").strip()
    if reach.lower().startswith("session:"):
        decl_r = reach.split(":", 1)[1].strip()
        if decl_r and decl_r.lower() not in (HERMES_DEFAULT_SESSION, "default", "hermes_persistent", "global", HERMES_GLOBAL_SESSION):
            return decl_r

    if any(k_lower.startswith(p) for p in PERSISTENT_KEY_PREFIXES):
        declared = str(meta.get("session_id") or meta.get("source_session_id") or "").strip()
        if declared and declared.lower() not in (HERMES_DEFAULT_SESSION, "default", "hermes_persistent", "global", HERMES_GLOBAL_SESSION):
            return declared
        return HERMES_GLOBAL_SESSION
    # R2-2: metadata fallback rozpoznaje obie kolumny pochodzenia sesji.
    rec_session = meta.get("session_id") or meta.get("source_session_id")
    if rec_session:
        rec_s_str = str(rec_session)
        if rec_s_str in ("hermes_persistent", "global", HERMES_GLOBAL_SESSION):
            return HERMES_GLOBAL_SESSION
        if rec_s_str not in (HERMES_DEFAULT_SESSION, "default", ""):
            return rec_s_str
        return str(rec_session)

    return None


def is_session_accessible(effective_session: str | None, requested_session_id: str | None) -> bool:
    """Evaluates session isolation: shared sessions accessible to all, private require match."""
    if effective_session is None or effective_session == HERMES_GLOBAL_SESSION:
        return True

    clean_req = str(requested_session_id).replace("session_", "").strip() if requested_session_id is not None else ""
    clean_eff = str(effective_session).replace("session_", "").strip()

    if clean_eff in (HERMES_DEFAULT_SESSION, "default") or not clean_eff:
        return clean_req in (HERMES_DEFAULT_SESSION, "default", "")

    return bool(clean_req and clean_req == clean_eff)


class HotBufferPolicy:
    """Active L1 working memory hot buffer policy (FIFO ring buffer, default capacity 30, TTL 900s)."""

    def __init__(self, maxlen: int = 30, ttl_seconds: float = 900.0) -> None:
        self.maxlen = maxlen
        self.ttl_seconds = ttl_seconds
        self._lock = threading.RLock()
        self._buffer: deque[HotBufferEntry] = deque(maxlen=maxlen)
        self.superseded_history: set[str] = set()

    def append(self, entry: HotBufferEntry | Mapping[str, _HotVal]) -> None:
        """Appends an entry to the hot buffer, removing existing entry with same key if present."""
        with self._lock:
            if isinstance(entry, HotBufferEntry):
                ent = entry
            elif hasattr(entry, "get"):
                ent = HotBufferEntry(
                    key=entry["key"],
                    value=entry.get("value", entry.get("object", "")),
                    confidence=float(entry.get("confidence", 1.0)),
                    source_type=entry.get("source_type", "user_explicit"),
                    timestamp=float(entry.get("timestamp", time.time())),
                    is_superseded=not is_record_active(entry, allow_reverification=True),
                    metadata=dict(entry.get("metadata") or {}),
                )
            else:
                return
            if ent.is_superseded:
                self.superseded_history.add(ent.key)
                self.superseded_history.add(ent.key.lower())
            else:
                self.superseded_history.discard(ent.key)
                self.superseded_history.discard(ent.key.lower())
            self.purge(ent.key)
            self._buffer.append(ent)

    def update(
        self,
        key: str,
        value: Any,
        confidence: float = 1.0,
        metadata: Mapping[str, _HotVal] | None = None,
        source_type: str = "user_explicit",
        timestamp: float | None = None,
    ) -> HotBufferEntry:
        """Appends or updates a key in the working memory hot buffer."""
        with self._lock:
            now = time.time() if timestamp is None else timestamp
            meta = dict(metadata or {})
            is_sup = not is_record_active({"metadata": meta}, allow_reverification=True)
            if is_sup:
                self.superseded_history.add(key)
                self.superseded_history.add(key.lower())
            else:
                self.superseded_history.discard(key)
                self.superseded_history.discard(key.lower())
            entry = HotBufferEntry(
                key=key,
                value=value,
                confidence=confidence,
                source_type=source_type,
                timestamp=now,
                is_superseded=is_sup,
                metadata=meta,
            )
            self.purge(key)
            self._buffer.append(entry)
            return entry

    @staticmethod
    def _safe_norm_eav(raw: str) -> str:
        s = str(raw or "").strip()
        if ":" not in s:
            return s.lower()
        try:
            return normalize_eav_key(s)
        except ValueError:
            return s.lower()

    def purge(self, key: str) -> int:
        """Purges any entries matching key (case-insensitively and EAV-normalized)."""
        with self._lock:
            initial_len = len(self._buffer)
            k_low = str(key or "").strip().lower()
            k_norm = self._safe_norm_eav(str(key or ""))
            remaining = [e for e in self._buffer if e.key != key and e.key.lower() != k_low and (not k_norm or self._safe_norm_eav(e.key) != k_norm)]
            self._buffer = deque(remaining, maxlen=self.maxlen)
            purged = initial_len - len(self._buffer)
            if purged > 0:
                log_event("l1_working.hot_buffer", "DEBUG", "[HotBuffer] Purged %d entry for key='%s'", purged, key)
            return purged

    evict = purge

    def mark_superseded(self, key: str) -> int:
        """Marks any entries with key as superseded and purges them from active buffer."""
        with self._lock:
            self.superseded_history.add(key)
            k_low = str(key or "").strip().lower()
            self.superseded_history.add(k_low)
            k_norm = self._safe_norm_eav(str(key or ""))
            if k_norm:
                self.superseded_history.add(k_norm)
            count = 0
            for entry in self._buffer:
                if entry.key == key or entry.key.lower() == k_low or (k_norm and self._safe_norm_eav(entry.key) == k_norm):
                    entry.is_superseded = True
                    count += 1
            self.purge(key)
            return count

    def reconcile_superseded(self, superseded_keys: Any) -> int:
        """V109 Pillar 1: Batch-marks and purges all superseded keys from L1 hot buffer."""
        with self._lock:
            total_purged = 0
            for k in list(superseded_keys or []):
                if k:
                    self.superseded_history.add(str(k))
                    total_purged += self.mark_superseded(str(k))
            return total_purged

    def get_session_entries(self, session_id: str | None = None) -> list[HotBufferEntry]:
        """V109 Pillar 1: Returns unreconciled L1 entries associated with session_id."""
        with self._lock:
            out: list[HotBufferEntry] = []
            for it in self._buffer:
                if (
                    it.is_superseded
                    or it.key in self.superseded_history
                    or it.key.lower() in self.superseded_history
                    or not is_record_active(it, allow_reverification=True)
                ):
                    continue
                consolidated_sessions = it.metadata.get("l2_consolidated_sessions")
                if consolidated_sessions is not None:
                    if session_id and session_id in consolidated_sessions:
                        continue
                elif it.metadata.get("l2_consolidated"):
                    continue
                raw_sess = str(it.metadata.get("session_id") or "")
                eff_sess = extract_effective_session(it.key, it.metadata) or ""
                if session_id:
                    if (
                        raw_sess == session_id
                        or eff_sess == session_id
                        or (
                            session_id != "idle_sess"
                            and not it.metadata.get("seeded_from_kv")
                            and raw_sess in ("", "default", HERMES_DEFAULT_SESSION, HERMES_GLOBAL_SESSION)
                        )
                    ):
                        out.append(it)
                else:
                    out.append(it)
            return out

    def get_active(
        self,
        session_id: str | None = None,
        now: float | None = None,
    ) -> list[HotBufferEntry]:
        """Returns active, non-superseded, non-suspended, non-churn hot buffer entries within TTL window."""
        with self._lock:
            current_time = time.time() if now is None else now
            cutoff = current_time - self.ttl_seconds

            valid_items: list[HotBufferEntry] = []
            for it in self._buffer:
                if it.timestamp < cutoff:
                    continue
                if (
                    it.is_superseded
                    or it.key in self.superseded_history
                    or it.key.lower() in self.superseded_history
                    or it.metadata.get("vector_tombstone_pending")
                    or not is_record_active(it, allow_reverification=True)
                ):
                    continue
                if is_conversational_churn(it.key, str(it.value)):
                    continue
                eff_sess = extract_effective_session(it.key, it.metadata)
                if session_id and not is_session_accessible(eff_sess, session_id):
                    continue
                valid_items.append(it)

            seen_keys: set[str] = set()
            deduped: list[HotBufferEntry] = []
            for it in reversed(valid_items):
                if it.key not in seen_keys:
                    seen_keys.add(it.key)
                    deduped.append(it)
            deduped.reverse()
            return deduped

    def seed_from_kv(
        self,
        kv_store: Any,
        max_age_seconds: float | None = None,
        limit: int | None = None,
    ) -> int:
        """Seeds hot buffer from persistent KV store."""
        with self._lock:
            if kv_store is None:
                return 0
            age = max_age_seconds if max_age_seconds is not None else self.ttl_seconds
            lim = limit if limit is not None else self.maxlen

            items: list[Mapping[str, Any]] = []
            if hasattr(kv_store, "get_recent_sync"):
                try:
                    raw_items = kv_store.get_recent_sync(max_age_seconds=age, limit=lim)
                    if isinstance(raw_items, list):
                        items = raw_items
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("l1_working.hot_buffer", "WARNING", "[HotBuffer] seed_from_kv error: %s", exc)
                    return 0

            if not items:
                return 0

            seeded = 0
            for it in items:
                if not it:
                    continue
                row = dict(it)
                rec = MemoryRecord.from_kv_row(row)
                if rec is None:
                    log_event("l1_working.hot_buffer", "DEBUG", "[HotBuffer] seed skip key=%r: unparsable KV row", row.get("key"))
                    continue
                raw_meta: dict[str, Any] = row.get("metadata") or {}
                meta: dict[str, Any] = dict(raw_meta)
                meta.update(dict(rec.metadata or {}))
                orig_sess = rec.source_session_id or raw_meta.get("session_id") or raw_meta.get("source_session_id")
                if orig_sess and not meta.get("session_id"):
                    meta["session_id"] = str(orig_sess)
                if not meta.get("source_type"):
                    raw_src: Any = row.get("source_type") or rec.source_type
                    if raw_src is not None:
                        meta["source_type"] = str(raw_src.value if hasattr(raw_src, "value") else raw_src)
                if not is_record_active(rec, allow_reverification=True):
                    continue
                # R2-2: provenance marker — seeded records are not current-session
                # activity and must not be promoted/re-written by foreign sessions.
                meta["seeded_from_kv"] = True
                self.append(
                    {
                        "key": rec.key,
                        "value": rec.value,
                        "timestamp": float(rec.timestamp),
                        "confidence": float(rec.confidence),
                        "metadata": meta,
                        "source_type": rec.source_type,
                    }
                )
                seeded += 1
            log_event("l1_working.hot_buffer", "DEBUG", "[HotBuffer] Seeded %d items from KVStore", seeded)
            return seeded

    def clear(self) -> None:
        """Clears all entries in buffer."""
        with self._lock:
            self._buffer.clear()
            self.superseded_history.clear()

    def __len__(self) -> int:
        return len(self._buffer)

    def __iter__(self):
        return iter(self._buffer)


HotKVBuffer = HotBufferPolicy






if TYPE_CHECKING:
    HybridMemoryEngine = Any



class PrefixCacheGuard:
    """
    Krok B: Prefix Cache Guard.

    Generuje deterministyczny, niezmienny blok stanu wstrzykiwany do system_prompt
    na samym początku sesji. Zapobiega unieważnieniu bufora KV Cache (prefix cache)
    w lokalnych silnikach inferencji (llama-cpp-python, vLLM, Ollama).
    """

    @staticmethod
    def build_immutable_prefix(
        verified_state: Mapping[str, MemoryRecord | Mapping[str, _HotVal]],
        system_rules: list[str] | None = None,
        base_entities: list[dict[str, str]] | None = None,
    ) -> str:
        """
        Tworzy deterministyczny ciąg znaków promptu bazowego z posortowanymi kluczami.
        """
        lines = [
            "# === HERMES AGENT IMMUTABLE KERNEL STATE ===",
            "<!-- KV-CACHE-PREFIX-GUARD: DO NOT MODIFY DURING SESSION -->",
        ]

        if system_rules:
            lines.append("## System Constraints:")
            for rule in sorted(system_rules):
                lines.append(f"- {rule}")

        if verified_state:
            lines.append("## Verified Source-of-Truth State:")
            # Sortowanie kluczy dla deterministycznego cache hitu
            for k in sorted(verified_state.keys()):
                v = verified_state[k]
                val_repr = v.get("value") if hasattr(v, "get") else v
                lines.append(f"- {k}: {native_json.dumps_str(val_repr, ensure_ascii=False, default=str)}")

        if base_entities:
            lines.append("## Registered Canonical Entities:")
            for item in sorted(base_entities, key=lambda x: x.get("id", "")):
                lines.append(f"- {item.get('id')}: {item.get('name')} (aliases: {', '.join(sorted(item.get('aliases', [])))})")

        lines.append("# === END OF IMMUTABLE KERNEL STATE ===\n")
        return "\n".join(lines)


class HermesSessionHook:
    """
    Session Hook zarządzający cyklem życia sesji w Hermes Agent:
    - on_session_start: wstrzyknięcie niezmiennego prefixu
    - on_session_end: asynchroniczny Sleep Cycle (konsolidacja i GC)
    """

    def __init__(self, memory_engine: HybridMemoryEngine, *, compiler_fn: Any | None = None):
        self.engine: HybridMemoryEngine = memory_engine
        # V362-W2A: wspóółpracownicy silnika rozwiązywani RAZ na granicy kompozycji
        # (hook bywa budowany na stubach z podzbiorem atrybutów — v330c/v331).
        # Pola `X | None` inicjalizowane w __init__ — zero dynamicznego dookreslania
        # atrybutow silnika w sciezkach wywolania (sond self.* usuniete).
        self._engine_write_path: Any | None = getattr(memory_engine, "write_path", None)
        self._engine_hot_buffer: Any | None = getattr(memory_engine, "hot_buffer", None)
        self._engine_trajectory_buffer: Any | None = getattr(memory_engine, "trajectory_buffer", None)
        self._engine_kv: Any | None = getattr(memory_engine, "kv", None)
        self.active_sessions: dict[str, dict[str, Any]] = {}
        self._proposed_sop_ids: set[str] = set()
        self._consolidated_sessions: set[str] = set()
        self._compiler_fn = compiler_fn
        self._boundary_reset_applied: bool = False

    def _cleanup_stale_sessions(self, ttl_seconds: float = 7200.0) -> int:
        """Prunes orphaned sessions older than ttl_seconds (default 2 hours)."""
        now = time.time()
        stale_ids = [sid for sid, meta in self.active_sessions.items() if now - meta.get("start_time", now) > ttl_seconds]
        for sid in stale_ids:
            del self.active_sessions[sid]
        if stale_ids:
            log_event("l1_working", "DEBUG", "Pruned %d stale sessions from HermesSessionHook", len(stale_ids))
        return len(stale_ids)

    async def on_session_start(
        self,
        session_id: str,
        active_entities: list[str] | None = None,
        system_rules: list[str] | None = None,
    ) -> dict[str, str | dict[str, MemoryRecord | dict[str, _HotVal]]]:
        """
        Huk wywoływany na początku sesji:
        Pobiera niezmienny stan L2 i generuje prefix cache guard.
        """
        self._cleanup_stale_sessions()
        self._consolidated_sessions.discard(session_id)

        # Izolacja sesji: histereza wag L0 TTT (gamma=0.90) i ciągłość (s0, s1, s2) L1 JEPA.
        # V330-C F-12b: boundary reset DOKŁADNIE RAZ — flaga idempotencji ustawiana PO
        # wykonaniu resetu; replay aktywnej sesji (on_session_start tego samego id) nie
        # odpala go ponownie. Reset flagi następuje w on_session_end po konsolidacji.
        if not self._boundary_reset_applied:
            if hasattr(self.engine, "ttt") and self.engine.ttt is not None and hasattr(self.engine.ttt, "reset_session"):
                self.engine.ttt.reset_session(gamma=0.90)
            if hasattr(self.engine, "latent") and self.engine.latent is not None:
                if hasattr(self.engine.latent, "soft_session_reset"):
                    self.engine.latent.soft_session_reset(gamma=0.85)
                elif hasattr(self.engine.latent, "reset"):
                    self.engine.latent.reset()
            self._boundary_reset_applied = True

        if active_entities is not None:
            entities = list(active_entities)
        else:
            try:
                entities = [e["canonical_id"] for e in DomainProfileRegistry.get_instance().get_all_entities() if "canonical_id" in e]
            except (sqlite3.Error, OSError, KeyError, ValueError, RuntimeError, AttributeError) as exc:
                log_event("l1_working.session_tracker", "DEBUG", "DomainProfileRegistry entity fetch failed: %s", exc)
                entities = []
        verified_states = await self.engine.kv.get_states(entities)

        prefix_prompt = PrefixCacheGuard.build_immutable_prefix(
            verified_state=verified_states,
            system_rules=system_rules or ["Deterministic execution required", "Use search_memory for dynamic relations"],
        )

        session_meta = {
            "session_id": session_id,
            "start_time": time.time(),
            "entities": entities,
            "prefix_prompt": prefix_prompt,
        }
        self.active_sessions[session_id] = session_meta

        return {
            "session_id": session_id,
            "prefix_system_prompt": prefix_prompt,
            "verified_states": verified_states,
        }

    def get_touched_keys(self, session_id: str) -> set[str]:
        """Pobiera i czyści zbiór kluczy zmodyfikowanych w bieżącej sesji (wraz z buforem L1)."""
        keys: set[str] = set()
        write_path = self._engine_write_path
        if write_path is not None:
            keys.update(write_path.session_touched_keys.pop(session_id, set()))
            if session_id != "idle_sess":
                keys.update(write_path.session_touched_keys.pop("default", set()))
        sess_meta = self.active_sessions.get(session_id, {})
        if "touched_keys" in sess_meta:
            keys.update(sess_meta.get("touched_keys", set()))
        hot_buf = self._engine_hot_buffer
        # R2-2: `session_id is None` (session-less end) has no session scope —
        # reading the whole buffer here would mark historical keys for rewrite.
        if hot_buf is not None and session_id is not None:
            for entry in hot_buf.get_session_entries(session_id):
                if entry.key:
                    keys.add(str(entry.key))
        return keys

    def has_session_activity(self, session_id: str) -> bool:
        """Sprawdza czy sesja wygenerowała jakiekolwiek mutacje lub trajektorie."""
        write_path = self._engine_write_path
        if write_path is not None:
            if session_id in write_path.session_touched_keys and write_path.session_touched_keys[session_id]:
                return True
            if session_id != "idle_sess" and write_path.session_touched_keys.get("default"):
                return True
        sess_meta = self.active_sessions.get(session_id, {})
        if sess_meta.get("touched_keys"):
            return True
        hot_buf = self._engine_hot_buffer
        if hot_buf is not None:
            if hot_buf.get_session_entries(session_id):
                return True
        if session_id in self._consolidated_sessions:
            return False
        traj_buf = self._engine_trajectory_buffer
        if traj_buf is not None and session_id in traj_buf._session_ids:
            return True
        return False

    async def on_session_end(
        self,
        session_id: str,
        trigger_sleep_cycle: bool = True,
    ) -> SleepCycleReceipt:
        """
        Huk wywoływany po zakończeniu sesji:
        1. Szybkie wyjście (< 5ms) jeśli brak aktywności i mutacji w sesji.
        2. Opróżnienie kolejki commitów.
        3. Opcjonalne uruchomienie nocnej fazy konsolidacji (Sleep Cycle) zawężonej do zmodyfikowanych encji.
        """
        t0 = time.perf_counter()

        # 0. Fast-Exit (< 5ms) jeśli brak jakiejkolwiek aktywności lub mutacji w sesji
        if not self.has_session_activity(session_id):
            if session_id in self.active_sessions:
                del self.active_sessions[session_id]
            self._boundary_reset_applied = False
            return SleepCycleReceipt(
                status="idempotent_noop",
                duration_ms=max(0.01, (time.perf_counter() - t0) * 1000.0),
            )

        # 1. Przetworzenie wszystkich zaległych rekordów
        if hasattr(self.engine, "process_all_pending"):
            proc = self.engine.process_all_pending()
            if inspect.isawaitable(proc):
                await proc

        # 2. Uruchomienie fazy snu (zawężonej do zmodyfikowanych kluczy)
        stats = SleepCycleReceipt()
        if trigger_sleep_cycle:
            touched_keys = self.get_touched_keys(session_id)
            if touched_keys:
                # Sciezka zaweżona: koszt ~ms (pomiary V88b/T4: 3-30 ms na 150 rekordach).
                stats = await self.engine.auditor.run_sleep_cycle_consolidation(touched_keys=touched_keys)
                stats = await self._reconcile_l1_to_l2(session_id, touched_keys, stats)
            else:
                stats = SleepCycleReceipt(status="consolidation_deferred")

            # V362-W2A: blok auto-propose skill compilation usunięty jako martwa
            # ścieżka. Sonda `engine.sleep_baker` / `engine.auditor.sleep_baker` /
            # `engine.skill_compiler` / `engine.compile_sop_to_skill` była zawsze
            # None — żaden obiekt w src/ ani testach nie ustawia tych atrybutów
            # (jedyne życiowe SOP-y trzyma engine.procedural_store; podłączenie go
            # tutaj zmieniłoby semantykę biznesową, więc pozostaje wyłączone).
            # stats.proposed_skills pozostaje domyślnie pustą listą (msgspec default).

        # 3. Zakończenie sesji
        if session_id in self.active_sessions:
            del self.active_sessions[session_id]
        self._consolidated_sessions.add(session_id)

        # Izolacja sesji: histereza wag L0 TTT (gamma=0.90) i ciągłość (s0, s1, s2) L1 JEPA
        if hasattr(self.engine, "ttt") and self.engine.ttt is not None and hasattr(self.engine.ttt, "reset_session"):
            self.engine.ttt.reset_session(gamma=0.90)
        if hasattr(self.engine, "latent") and self.engine.latent is not None:
            if hasattr(self.engine.latent, "soft_session_reset"):
                self.engine.latent.soft_session_reset(gamma=0.85)
            elif hasattr(self.engine.latent, "reset"):
                self.engine.latent.reset()
        # Reset flagi po zakończeniu sesji, aby następne on_session_start mogło wykonać boundary reset.
        self._boundary_reset_applied = False

        return msgspec.structs.replace(
            stats,
            duration_ms=max(float(getattr(stats, "duration_ms", 0.0) or 0.0), (time.perf_counter() - t0) * 1000.0),
        )

    @staticmethod
    def _find_superseded_in_kv(kv: Any, touched_keys: set[str]) -> set[str]:
        superseded: set[str] = set()
        if kv is None or not touched_keys:
            return superseded
        try:
            get_fn = getattr(kv, "get_state_sync", None) or getattr(kv, "get_sync", None)
            if callable(get_fn):
                for k in touched_keys:
                    data = get_fn(k)
                    if not data:
                        continue
                    if record_epistemic_status(data) is EpistemicStatus.SUPERSEDED:
                        superseded.add(str(k))
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l1_working", "DEBUG", "[L1->L2] KV superseded check error: %s", exc)
        return superseded

    @staticmethod
    def _reconcile_hot_buffer(
        hot_buf: Any,
        session_id: str | None,
        superseded_keys: set[str],
        touched_keys: set[str],
    ) -> int:
        if hot_buf is None:
            return 0
        l1_promoted = 0
        # R2-2: session-scoped marks only — never fold the whole historical
        # `superseded_history` into the rewrite set (it belongs to old sessions).
        if touched_keys and hasattr(hot_buf, "superseded_history") and hasattr(hot_buf, "_buffer"):
            with hot_buf._lock:
                history = hot_buf.superseded_history
                for k in touched_keys:
                    if k in history or k.lower() in history:
                        superseded_keys.add(str(k))
                for entry in hot_buf._buffer:
                    if (entry.is_superseded or not is_record_active(entry, allow_reverification=True)) and entry.key in touched_keys:
                        superseded_keys.add(entry.key)
        if superseded_keys and hasattr(hot_buf, "reconcile_superseded"):
            hot_buf.reconcile_superseded(superseded_keys)
        # R2-2: promotion marks entries `l2_consolidated`; without a session id
        # `get_session_entries(None)` returns the whole buffer, which would mark
        # foreign/historical keys for rewrite, so skip that path.
        if session_id is not None and hasattr(hot_buf, "get_session_entries"):
            for entry in hot_buf.get_session_entries(session_id):
                if entry.key not in superseded_keys:
                    sessions_set = entry.metadata.setdefault("l2_consolidated_sessions", set())
                    if isinstance(sessions_set, list):
                        sessions_set = set(sessions_set)
                        entry.metadata["l2_consolidated_sessions"] = sessions_set
                    sessions_set.add(session_id)
                    entry.metadata["l2_consolidated"] = True
                    l1_promoted += 1
        return l1_promoted

    @staticmethod
    async def _write_superseded_to_store(wp: Any, kv: Any, superseded_keys: set[str]) -> None:
        for sk in superseded_keys:
            try:
                record = None
                if kv is not None:
                    if hasattr(kv, "get_state_sync"):
                        record = kv.get_state_sync(sk)
                    elif hasattr(kv, "get_state"):
                        res = kv.get_state(sk)
                        record = await res if inspect.isawaitable(res) else res
                # R2-2: never materialize an empty replacement record for a key
                # that does not exist in KV — that would fabricate a tombstone
                # with value="" and bump the write sequence for nothing.
                if not record:
                    log_event(
                        "l1_working", "DEBUG",
                        "[L1->L2] supersede skip %s: branch=missing_kv_record", sk,
                    )
                    continue
                meta = dict(record.get("metadata") or {})
                if record_epistemic_status(record) is EpistemicStatus.SUPERSEDED:
                    log_event(
                        "l1_working", "DEBUG",
                        "[L1->L2] supersede skip %s: branch=already_superseded", sk,
                    )
                    continue
                val = record.get("value", "")
                stamp_epistemic_status(meta, EpistemicStatus.SUPERSEDED)
                meta["superseded_at"] = time.time()
                if wp is not None:
                    cmd = WriteCommand(
                        key=sk,
                        value=val,
                        status=EpistemicStatus.SUPERSEDED,
                        metadata=meta,
                        reason="l1_reconcile_superseded",
                    )
                    if callable(getattr(wp, "write_command_async", None)):
                        await wp.write_command_async(cmd)
                    elif callable(getattr(wp, "write_async", None)):
                        await wp.write_async(key=sk, value=val, metadata=meta, reason="l1_reconcile_superseded")
                    elif callable(getattr(wp, "write_command", None)):
                        wp.write_command(cmd)
                    elif callable(getattr(wp, "write", None)):
                        wp.write(key=sk, value=val, metadata=meta, reason="l1_reconcile_superseded")
                    else:
                        log_event(
                            "l1_working", "WARNING",
                            "[L1->L2] write path has no write/write_async — supersede skipped for %s", sk,
                        )
                else:
                    log_event("l1_working", "WARNING", "[L1->L2] EpistemicWritePath absent — skipping supersede write for %s", sk)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l1_working", "DEBUG", "[L1->L2] Reconcile write_path error for %s: %s", sk, exc)

    async def _reconcile_l1_to_l2(
        self,
        session_id: str | None,
        touched_keys: set[str],
        stats: SleepCycleReceipt,
    ) -> SleepCycleReceipt:
        """V109 Pillar 1: Dynamiczna Rekoncyliacja i Wygaszanie Pamięci Roboczej (L1 -> L2)."""
        hot_buf = self._engine_hot_buffer
        kv = self._engine_kv
        wp = self._engine_write_path

        superseded_keys = self._find_superseded_in_kv(kv, touched_keys)
        l1_promoted = self._reconcile_hot_buffer(hot_buf, session_id, superseded_keys, touched_keys)
        await self._write_superseded_to_store(wp, kv, superseded_keys)

        facts_sup = max(int(getattr(stats, "facts_superseded", 0) or 0), len(superseded_keys)) if superseded_keys else int(getattr(stats, "facts_superseded", 0) or 0)
        total_reconciled = max(int(getattr(stats, "consolidated_records", 0) or 0), facts_sup + l1_promoted)
        return msgspec.structs.replace(stats, facts_superseded=facts_sup, consolidated_records=total_reconciled)


"""V273 T3 (F-116): dual-delta-queue po zapisie — recall nie może płacić pełnej fali.

gather/PPR za każdy remember (prod: p95 111->393 ms, root gather_candidates 70%).
Ścieżka write wrzuca klucze do kolejki delta (RAM, FIFO z capem); gather po zapisie
przechodzi w tryb inkrementalny: pełny PPR raz na falę (cap_ppr), potem tylko delta.
"""


_DELTA_QUEUE_MAXSIZE = 1024
_DELTA_WAVE_TTL = 5.0  # s — fala zapisu wygasa, jeśli nikt jej nie skonsumuje (brak PPR)
_DELTA_QUEUE_LOCK = threading.Lock()
_DELTA_QUEUE: list[tuple[float, str]] = []          # (monotonic, key)
_DELTA_CONSUMED_AT: float = 0.0                     # ostatnia konsumpcja (pełny recompute)

def mark_write_delta(keys: Iterable[str]) -> int:
    """Ścieżka write: zarejestruj świeżo zapisane klucze w kolejce delta (cap 1024)."""
    if not keys:
        return 0
    now = time.monotonic()
    with _DELTA_QUEUE_LOCK:
        for k in keys:
            _DELTA_QUEUE.append((now, str(k)))
        overflow = len(_DELTA_QUEUE) - _DELTA_QUEUE_MAXSIZE
        if overflow > 0:
            del _DELTA_QUEUE[:overflow]
        return len(_DELTA_QUEUE)


def pending_delta_keys() -> list[str]:
    """Podgląd kolejki delta (bez konsumpcji) — diagnostyka fali zapisu."""
    return [k for _ts, k in _prune_delta_queue()]


def _prune_delta_queue() -> list[tuple[float, str]]:
    """Fala zapisu wygasa po _DELTA_WAVE_TTL s (gdy brak ścieżki PPR do jej konsumpcji)."""
    now = time.monotonic()
    with _DELTA_QUEUE_LOCK:
        if _DELTA_QUEUE and now - _DELTA_QUEUE[0][0] > _DELTA_WAVE_TTL:
            _DELTA_QUEUE[:] = [e for e in _DELTA_QUEUE if now - e[0] <= _DELTA_WAVE_TTL]
        return list(_DELTA_QUEUE)


def consume_delta_queue() -> list[str]:
    """Konsumuje kolejkę delta (full recompute raz na falę, potem tylko delta keys)."""
    global _DELTA_CONSUMED_AT
    with _DELTA_QUEUE_LOCK:
        keys = [k for _, k in _DELTA_QUEUE]
        _DELTA_QUEUE.clear()
        _DELTA_CONSUMED_AT = time.monotonic()
    return keys


def drain_delta_wave() -> list[str]:
    """Atomowo: prune wygasłej fali i konsumpcja kolejki w JEDNYM locku.

    R2-2: `take_wave` nie może składać się z `pending_delta_keys()` +
    `consume_delta_queue()` — klucze dopisane między tymi dwoma wejściami do
    locka były gubione przez `clear()`. Branie i czyszczenie jest nierozdzielne.
    """
    global _DELTA_CONSUMED_AT
    now = time.monotonic()
    with _DELTA_QUEUE_LOCK:
        if _DELTA_QUEUE and now - _DELTA_QUEUE[0][0] > _DELTA_WAVE_TTL:
            _DELTA_QUEUE[:] = [e for e in _DELTA_QUEUE if now - e[0] <= _DELTA_WAVE_TTL]
        keys = [k for _, k in _DELTA_QUEUE]
        if keys:
            _DELTA_QUEUE.clear()
            _DELTA_CONSUMED_AT = now
    return keys


def take_wave(limit: int) -> tuple[list[str], int | None]:
    """V273 T3: bierz falę zapisu — (delta_keys, cap_ppr) dla inkrementalnego PPR;
    pusta fala -> ([], None) i pełny PPR bez zmian kosztu."""
    wave = drain_delta_wave()
    if wave:
        return wave, min(max(limit, 8), 64)
    return [], None

