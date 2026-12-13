"""Ring 3 (cognition): Declarative Consolidation & Saga/Audit Sleep Pipeline."""
from __future__ import annotations

import asyncio
import inspect
import math
import re
import sqlite3
import time
import warnings
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
from scipy.stats import chi2, spearmanr, wasserstein_distance
from scipy.stats import f as f_dist
from sklearn.covariance import LedoitWolf, MinCovDet
from statsmodels.tsa.stattools import adfuller, kpss

from atlas_memory.cognition.active_sensing import get_active_sensing_engine
from atlas_memory.cognition.arbiter import (
    ConflictArbiter,
    EpistemicCoordinate,
    EpistemicDecisionKernel,
    entity_root,
)
from atlas_memory.cognition.ingest import resolve_default_mnemosyne_db_path
from atlas_memory.cognition.nlp import is_discourse_garbage_subject
from atlas_memory.math import tier0
from atlas_memory.math.dynamics import select_priority_surprise_episodes
from atlas_memory.math.inference import BayesianPrecisionTensor, fit_regime_boundaries_gmm_bic
from atlas_memory.math.mcts import LatentMCTSPlanner
from atlas_memory.math.optimal_transport import compute_gromov_wasserstein_alignment
from atlas_memory.math.optimization import (
    CandidateFact,
    SalienceDecayEngine,
    are_orthogonal_slots,
    compute_two_part_mdl,
    connected_components_fiber_bundle,
    numpy_cosine_pairs,
    pick_canonical_fact,
    verify_schema_query_mi,
)
from atlas_memory.spec import text as native_json
from atlas_memory.spec.bus import CausalEdge, EpistemicStatus, SleepCycleReceipt, WriteCommand, is_record_active, stamp_epistemic_status
from atlas_memory.spec.constants import NREM_MAX_CANDIDATES_PER_CYCLE
from atlas_memory.spec.contracts import EpistemicInquiryEnvelope
from atlas_memory.spec.models import (
    MISSING_CONFIDENCE_DEFAULT,
    ConflictReport,
    ConsolidationStats,
    DeclarativeConsolidationStats,
    EpistemicSource,
    MemoryRecord,
    SurpriseEpisode,
    resolve_confidence,
)
from atlas_memory.spec.protocols import emit_log_event as log_event
from atlas_memory.spec.protocols import get_telemetry_sink
from atlas_memory.spec.text import DELETE_PROTECTED_PREFIXES
from atlas_memory.substrate.arrow_causal import (
    decode_kv_snapshot_value,
    filter_kv_snapshot_arrow,
    kv_rows_to_arrow,
)
from atlas_memory.substrate.graph_store import LadybugGraphStore
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.lakehouse import CognitiveLakehouse
from atlas_memory.substrate.vector_index import USearchVectorStore, normalize_upsert_key
from atlas_memory.substrate.write_path import EpistemicWritePath

DEFAULT_COSINE_THRESHOLD: float = 0.86
DEFAULT_GC_CONF_FLOOR: float = 0.2
DEFAULT_FACT_BATCH_CAP: int = 500

SUPERSESSION_REASON: str = "declarative_supersession"
SALIENCE_GC_REASON: str = "declarative_salience_gc"
# V353-C1: destructive sleep pruning is driven ONLY by an absolute quality floor and
# by real decay. A relative quantile cut deletes a fixed fraction of the batch even
# when the batch is uniformly healthy (20 fresh facts at confidence 0.72 lost 20/20
# because `np.quantile(confs, 0.15) + 1e-6` evaluated to 0.720001 > 0.72).
SALIENCE_HARD_FLOOR: float = 0.30
MDL_MIN_CLUSTER_SIZE: int = 4
MDL_MIN_SEMANTIC_SIMILARITY: float = 0.60

CONTROL_PREFIXES: tuple[str, ...] = (
    "atlas:",
    "sop:",
    "session_",
    "txn:",
    "transaction",
    "intent:",
    "hot:",
    "probe:",
    "watermark",
    "checkpoint",
)

GC_PROTECTED_PREFIXES: tuple[str, ...] = tuple(DELETE_PROTECTED_PREFIXES) + (
    "rule:",
    "preference:",
    "constraint:",
    "user:",
    "sop:",
    "atlas:",
    "hot:",
    "probe:",
    "watermark",
    "checkpoint",
)

PROVENANCE_SOURCE_TYPES: tuple[str, ...] = (
    "user_explicit",
    "tool_output",
    "tool_observation",
    "external_doc",
)

GARBAGE_TOMBSTONE_REASON: str = "discourse_garbage_tombstone"


def sims_blas(V_norm: np.ndarray, v_canon_norm: np.ndarray) -> np.ndarray:
    """BRAMKA T4: pojedynczy iloczyn macierzowy BLAS zamiast skalarnego np.dot w pętli.

    Równoważna per-wierszowej pętli np.dot (atol=1e-5): cos-sims znormalizowanych
    wektorów członków grupy MDL względem znormalizowanego wektora kanonicznego.
    """
    return tier0.sims_blas(V_norm, v_canon_norm)


def _topic_sims(v_canon: Any, member_vecs: list[Any]) -> np.ndarray:
    """Kolumna kosinusów członków grupy MDL (jedno wywołanie BLAS na grupę).

    Brak wektora kanonu / zerowa norma => sims = 0.0 (semantyka identyczna z pętlą skalarną:
    sim pozostaje 0.0, gdy v_mem/v_canon jest None lub norma <= 1e-9).
    """
    n = len(member_vecs)
    if v_canon is None or n == 0:
        return np.zeros(n, dtype=np.float64)
    canon = np.asarray(v_canon, dtype=np.float64).ravel()
    n1 = float(np.linalg.norm(canon))
    if not np.isfinite(n1) or n1 <= 1e-9:
        return np.zeros(n, dtype=np.float64)
    # Tier 0 (SALVAGE SA3 na RC): kolumna wektorów przez prealokowany bufor
    # C-contiguous math.tier0.stack_vectors (wiersz None => wiersz zerowy,
    # numerka identyczna z np.stack([...]) atol=1e-5) i jedna normalizacja
    # wierszowa tier0.row_normalized — zero per-element boxingu Pythona.
    V = tier0.stack_vectors(member_vecs, canon.shape[0], dtype=np.float64)
    return sims_blas(tier0.row_normalized(V, eps=1e-9), canon / n1)

_EPISODIC_NS_PARTS: frozenset[str] = frozenset({"ep", "episode", "obs", "observation", "run", "step", "attempt"})
_EPISODIC_LEAF_RE: re.Pattern[str] = re.compile(r"(?:^|[_\-])(?:ep|obs|run|step|attempt|v)?[_\-]?\d{1,12}$")


def _is_episodic_key(key: str) -> bool:
    parts = [p.strip() for p in str(key or "").split(":") if p.strip()]
    if len(parts) < 3:
        return False
    ns_l = parts[1].lower()
    leaf_l = parts[-1].lower()
    return ns_l in _EPISODIC_NS_PARTS or bool(_EPISODIC_LEAF_RE.search(leaf_l))


class DeclarativeConsolidator:
    """
    Kaskada L0 -> L1 -> L2 + Salience GC dla cyklu snu (V66 / V205).
    """

    def __init__(
        self,
        kv_store: Any = None,
        graph_store: Any = None,
        vector_store: Any = None,
        embedder: Callable[[str], Sequence[float]] | None = None,
        cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
        gc_conf_floor: float = DEFAULT_GC_CONF_FLOOR,
        fact_batch_cap: int = DEFAULT_FACT_BATCH_CAP,
        write_path: Any | None = None,
        precision_tensor: Any | None = None,
    ) -> None:
        self.kv_store = kv_store
        self.graph_store = graph_store
        self.vector_store = vector_store
        self._injected_embedder = embedder
        self.cosine_threshold = float(cosine_threshold)
        self.gc_conf_floor = float(gc_conf_floor)
        self.fact_batch_cap = max(2, int(fact_batch_cap))
        self.precision_tensor = precision_tensor
        self._blocked_roots = 0
        self._blocked_orthogonal_slots = 0
        if write_path is not None:
            self._write_path = write_path
        else:
            self._write_path = EpistemicWritePath(
                kv_store=kv_store,
                graph_store=graph_store,
                vector_store=vector_store,
            )

    def _resolve_embedder(self) -> Any | None:
        """Wybiera enkoder istniejącego indeksu wektorowego."""
        if self._injected_embedder is not None:
            return self._injected_embedder
        vs = self.vector_store
        if vs is None:
            return None
        encode = getattr(vs.encoder, "encode", None)
        if callable(encode):
            return encode
        return vs.encode

    @staticmethod
    def _is_control_key(key: str) -> bool:
        return key.startswith(CONTROL_PREFIXES)

    @staticmethod
    def _is_superseded(data: dict[str, Any], meta: dict[str, Any]) -> bool:
        return not (is_record_active(data, allow_reverification=True) and is_record_active({"metadata": meta}, allow_reverification=True))

    @classmethod
    def _is_active_candidate(cls, key: str, data: dict[str, Any], meta: dict[str, Any]) -> bool:
        """Aktywny, nie-superseded, deklaratywny rekord z treścią do porównania."""
        if not key or cls._is_control_key(key):
            return False
        if cls._is_superseded(data, meta):
            return False
        text = cls._value_text(data.get("value"))
        return text is not None and len(text) >= 3

    @staticmethod
    def _value_text(value: Any) -> str | None:
        """Normalizuje wartość deklaratywną do tekstu porównawczego."""
        if value is None:
            return None
        if isinstance(value, list) or hasattr(value, "items"):
            return native_json.dumps_str(value, ensure_ascii=False)
        if isinstance(value, str):
            return value.strip()
        return None

    def collect_candidates(self, all_states: Mapping[str, MemoryRecord | Mapping[str, str | float | int | bool | dict[str, str | float | int | bool | list[str] | None] | None]]) -> list[CandidateFact]:
        """Wyciąga kandydatów (aktywnych, nie-superseded) z deterministyczną kolejnością."""
        candidates: list[CandidateFact] = []
        for key, data in all_states.items():
            if not data:
                continue
            rec = MemoryRecord.from_kv_row(data)
            meta = rec.metadata or {}
            if not self._is_active_candidate(str(key), data, meta):
                continue
            candidates.append(
                CandidateFact(
                    key=str(key),
                    value=rec.value,
                    text=self._value_text(rec.value) or "",
                    confidence=float(rec.confidence),
                    timestamp=float(rec.timestamp),
                    metadata=meta,
                )
            )
        candidates.sort(key=lambda c: c.key)
        return candidates

    def find_pairs(
        self,
        candidates: list[CandidateFact],
        embedder: Any | None = None,
    ) -> list[tuple[str, str, float]]:
        """L0: pary (a, b, cosine) >= progu z poszanowaniem Entity-Root Guard i Fiber Bundle EAV."""
        if len(candidates) < 2:
            return []
        by_root: dict[str, list[CandidateFact]] = {}
        for c in candidates:
            if c.root:
                by_root.setdefault(c.root, []).append(c)
        cands_to_embed = [c for r_m in by_root.values() if len(r_m) >= 2 for c in r_m]
        if len(cands_to_embed) < 2:
            return []
        vec_map: dict[str, np.ndarray] = {}
        if self.vector_store is not None and hasattr(self.vector_store, "get_vectors_by_keys_sync"):
            try:
                candidate_keys = [c.key for c in cands_to_embed]
                vec_map = self.vector_store.get_vectors_by_keys_sync(candidate_keys)
            except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
                log_event("declarative_consolidator", "DEBUG", "get_vectors_by_keys_sync error: %s", exc)
        pairs: list[tuple[str, str, float]] = []
        for _root, r_m in by_root.items():
            if len(r_m) < 2:
                continue
            r_with_vec = [c for c in r_m if c.key in vec_map]
            r_vecs = [vec_map[c.key] for c in r_with_vec]
            if len(r_vecs) < 2:
                continue
            hits = numpy_cosine_pairs(r_vecs, self.cosine_threshold)
            for i, j, sim in hits:
                a, b = r_with_vec[i], r_with_vec[j]
                if not EpistemicDecisionKernel.can_supersede(a.key, b.key):
                    self._blocked_roots += 1
                    continue
                coord_a = EpistemicCoordinate.from_key(a.key)
                coord_b = EpistemicCoordinate.from_key(b.key)
                if are_orthogonal_slots(coord_a, coord_b):
                    self._blocked_orthogonal_slots += 1
                    continue
                pairs.append((a.key, b.key, sim))
        return pairs

    @staticmethod
    def connected_components(
        nodes: Sequence[str],
        pairs: Sequence[tuple[str, str, float]],
    ) -> list[list[str]]:
        """Delegates Fiber Bundle Clustering to `fiber_clustering.py`."""
        return connected_components_fiber_bundle(nodes, pairs)

    @classmethod
    def pick_canonical(
        cls,
        members: list[CandidateFact],
        precision_tensor: Any | None = None,
    ) -> CandidateFact:
        """Delegates canonical fact selection to `fiber_clustering.py`."""
        return pick_canonical_fact(members, precision_tensor=precision_tensor)

    async def _tombstone_views(self, key: str, subject: str, ts: float) -> None:
        """Synchronizes Qdrant and LadybugDB views after tombstone in KV."""
        if self.vector_store is not None:
            canon = normalize_upsert_key(key)
            for tgt in (canon, key, f"kv:{canon}"):
                if not tgt:
                    continue
                try:
                    await self.vector_store.delete_by_upsert_key(tgt)
                except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                    log_event("l3_procedural", "DEBUG", "qdrant tombstone delete failed for %s: %s", tgt, exc)
                    break
        if self.graph_store is not None:
            try:
                self.graph_store.mark_entity_superseded(subject, float(ts))
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l3_procedural", "DEBUG", "graph tombstone mark failed for %s: %s", subject, exc)

    async def _tombstone_discourse_garbage(
        self,
        all_states: dict[str, Any],
        stats: DeclarativeConsolidationStats,
    ) -> None:
        """Atomically marks active discourse garbage as tombstone (`is_superseded=True`)."""
        if self.kv_store is None:
            return
        blocked = tuple(p for p in GC_PROTECTED_PREFIXES if p != "fact:")
        for key in sorted(all_states):
            k = str(key)
            data = all_states[k]
            if not data:
                continue
            meta = data.get("metadata") or {}
            if self._is_superseded(data, meta) or self._is_control_key(k):
                continue
            if k.startswith(blocked):
                continue
            try:
                coord = EpistemicCoordinate.from_key(k)
                subject_seg = coord.entity_id or k
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l3_procedural.consolidator", "DEBUG", "EpistemicCoordinate.from_key fallback for %s: %s", k, exc)
                subject_seg = k
            if not (is_discourse_garbage_subject(subject_seg) or is_discourse_garbage_subject(k)):
                continue
            try:
                rev = int(meta.get("revision_count", 0)) if meta.get("revision_count") is not None else 0
            except (TypeError, ValueError) as exc:
                log_event("l3_procedural.consolidator", "WARNING", "Invalid revision_count for %s: %s", k, exc)
                rev = 0
            new_meta = dict(meta)
            stamp_epistemic_status(new_meta, EpistemicStatus.SUPERSEDED)
            new_meta.update(
                {
                    "superseded_at": time.time(),
                    "supersession_reason": GARBAGE_TOMBSTONE_REASON,
                    "revision_count": rev + 1,
                }
            )
            try:
                confidence = float(data.get("confidence", meta.get("confidence", 0.0)) or 0.0)
            except (TypeError, ValueError) as exc:
                log_event("l3_procedural.consolidator", "WARNING", "Invalid confidence for %s: %s", k, exc)
                confidence = 0.0
            try:
                if self._write_path is not None and hasattr(self._write_path, "write_async"):
                    await self._write_path.write_async(
                        key=k,
                        value=data.get("value"),
                        confidence=confidence,
                        metadata=new_meta,
                        reason="declarative_garbage_tombstone",
                    )
                else:
                    raise RuntimeError(f"DeclarativeConsolidator requires EpistemicWritePath for tombstone write ({k})")
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l3_procedural", "WARNING", "[DeclarativeCascade] garbage tombstone failed for %s: %s", k, exc)
                continue
            try:
                await self._tombstone_views(k, subject_seg, new_meta["superseded_at"])
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l3_procedural", "WARNING", "tombstone views sync failed for %s: %s", k, exc)
            all_states.pop(k, None)
            stats.garbage_tombstoned += 1
            log_event(
                "l3_procedural",
                "DEBUG",
                "Garbage tombstone: key=%s subject=%s revision_count=%d",
                k,
                subject_seg,
                rev + 1,
            )
        if stats.garbage_tombstoned > 0:
            log_event(
                "l3_procedural",
                "INFO",
                "Garbage tombstone batch completed: tombstoned=%d",
                stats.garbage_tombstoned,
                fields={"garbage_tombstoned": stats.garbage_tombstoned},
            )

    async def _mark_superseded(self, old: CandidateFact, canon: CandidateFact) -> bool:
        """Marks `old` as superseded in KV through EpistemicWritePath without deleting the record."""
        if self.kv_store is None:
            return False
        meta = dict(old.metadata)
        stamp_epistemic_status(meta, EpistemicStatus.SUPERSEDED)
        meta.update(
            {
                "superseded_by": canon.key,
                "superseded_at": time.time(),
                "supersession_reason": SUPERSESSION_REASON,
            }
        )
        if self._write_path is None and self.kv_store is not None:
            self._write_path = EpistemicWritePath(
                kv_store=self.kv_store,
                graph_store=self.graph_store,
                vector_store=self.vector_store,
            )
        if self._write_path is not None:
            cmd = WriteCommand(
                key=old.key,
                value=old.value,
                confidence=old.confidence,
                status=EpistemicStatus.SUPERSEDED,
                metadata=meta,
                reason=SUPERSESSION_REASON,
            )
            if hasattr(self._write_path, "write_command_async"):
                await self._write_path.write_command_async(cmd)
            elif hasattr(self._write_path, "write_command"):
                self._write_path.write_command(cmd)
            elif hasattr(self._write_path, "write_async"):
                await self._write_path.write_async(
                    key=old.key,
                    value=old.value,
                    confidence=old.confidence,
                    metadata=meta,
                    reason=SUPERSESSION_REASON,
                )
            elif hasattr(self._write_path, "write"):
                self._write_path.write(
                    key=old.key,
                    value=old.value,
                    confidence=old.confidence,
                    metadata=meta,
                    reason=SUPERSESSION_REASON,
                )
        if self.vector_store is not None:
            try:
                del_async = self.vector_store.delete_by_upsert_key
                del_sync = self.vector_store.delete_by_upsert_key_sync
                if callable(del_async):
                    await del_async(old.key)
                elif callable(del_sync):
                    del_sync(old.key)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l3_procedural", "DEBUG", "[DeclarativeCascade] vector eviction failed for %s: %s", old.key, exc)
        if self._write_path is not None and hasattr(self._write_path, "hot_buffer") and self._write_path.hot_buffer:
            self._write_path.hot_buffer.purge(old.key)
        try:
            await self._tombstone_views(old.key, old.root, meta["superseded_at"])
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l3_procedural", "DEBUG", "[DeclarativeCascade] views sync failed for %s: %s", old.key, exc)
        return True

    def _wire_supersession_edge(self, old_key: str, canon_key: str, confidence: float) -> bool:
        """Wires `(old)-[:SUPERSEDED_BY]->(canon)` and `(canon)-[:solves_conflict]->(old)` via EpistemicWritePath."""
        try:
            ok1 = self._write_path.commit_relation(
                str(old_key),
                "SUPERSEDED_BY",
                str(canon_key),
                confidence=float(confidence),
            )
            ok2 = self._write_path.commit_relation(
                str(canon_key),
                "solves_conflict",
                str(old_key),
                confidence=float(confidence),
            )
            return bool(ok1 or ok2)
        except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
            log_event("l3_procedural", "WARNING", "[DeclarativeCascade] graph edge wiring failed for %s: %s", old_key, exc)
            return False

    @classmethod
    def _has_provenance(cls, meta: dict[str, Any]) -> bool:
        if meta.get("provenance") or meta.get("source_episode") or meta.get("episode_id"):
            return True
        source = str(meta.get("source_type") or meta.get("source") or "")
        return source in PROVENANCE_SOURCE_TYPES

    @staticmethod
    def _is_temporary(key: str, meta: dict[str, Any]) -> bool:
        if meta.get("is_temporary") or meta.get("temporary") or meta.get("ttl") is not None:
            return True
        return key.startswith("temp:")

    @classmethod
    def is_gc_eligible(cls, key: str, data: Mapping[str, str | float | int | bool | dict[str, str | float | int | bool | list[str] | None] | None], meta: Mapping[str, str | float | int | bool | list[str] | None], gc_floor: float) -> bool:
        """Only temporary records without provenance and with `confidence < gc_floor` are GC eligible."""
        if not key or cls._is_superseded(data, meta):
            return False
        if key.startswith(GC_PROTECTED_PREFIXES) or cls._is_control_key(key):
            return False
        if not cls._is_temporary(key, meta):
            return False
        if cls._has_provenance(meta):
            return False
        try:
            confidence = float(data.get("confidence", 1.0))
        except (TypeError, ValueError) as exc:
            log_event("l3_procedural.consolidator", "WARNING", "GC confidence parse failed for %s: %s", key, exc)
            return False
        return confidence < gc_floor

    async def _delete_state(self, key: str) -> bool:
        """Deletes state through `EpistemicWritePath.delete_async`."""
        if self._write_path is None and self.kv_store is not None:
            self._write_path = EpistemicWritePath(
                kv_store=self.kv_store,
                graph_store=self.graph_store,
                vector_store=self.vector_store,
            )
        if self._write_path is not None and hasattr(self._write_path, "delete_async"):
            try:
                res = await self._write_path.delete_async(key, reason=SALIENCE_GC_REASON)
                return bool(res)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l3_procedural", "WARNING", "[DeclarativeCascade] delete_async failed for %s: %s", key, exc)
                return False
        if self._write_path is not None and hasattr(self._write_path, "delete"):
            try:
                res = self._write_path.delete(key, reason=SALIENCE_GC_REASON)
                return bool(res)
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l3_procedural", "WARNING", "[DeclarativeCascade] delete sync failed for %s: %s", key, exc)
                return False
        if self.kv_store is None:
            return False
        # V330-A F-01: brak getattr-omijania choke-pointu — ostatnią drogą bez write_path
        # jest wyłącznie audytowana brama wewnętrzna (zamknięty zbiór prefiksów). Usunięcie
        # kluczy domenowych (np. temp:/sop:) bez EpistemicWritePath jest celowo ODRZUCANE.
        gate_del = self.kv_store.inner_gate_delete_sync if self.kv_store is not None else None
        if callable(gate_del):
            try:
                return bool(gate_del(key, source_module="l3_procedural.declarative_consolidator"))
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l3_procedural", "WARNING",
                          "[DeclarativeCascade] V330-A inner gate rejected raw KV delete of %s: %s", key, exc)
                return False
        log_event("l3_procedural", "WARNING",
                  "[DeclarativeCascade] V330-A no write_path and no inner gate — delete of %s REFUSED", key)
        return False

    async def _fetch_all_states(self, candidate_keys: set[str] | None) -> dict[str, Any]:
        all_states: dict[str, Any] = {}
        if candidate_keys is not None:
            get_states: Any = self.kv_store.get_states if self.kv_store is not None else None
            if callable(get_states):
                fetched = await get_states(list(candidate_keys))
                all_states = dict(fetched) if fetched else {}
            elif hasattr(self.kv_store, "get_sync"):
                for k in candidate_keys:
                    val = self.kv_store.get_sync(k)
                    if val is not None:
                        all_states[k] = val if hasattr(val, "get") else {"value": val}
            get_arb: Any = self.kv_store.get_arbitration_candidates_sync if self.kv_store is not None else None
            if callable(get_arb):
                for k in list(candidate_keys):
                    try:
                        val_str = str((all_states.get(k) or {}).get("value", ""))
                        sibs = get_arb(key=k, value=val_str, limit=50)
                        if sibs:
                            for sk, sv in sibs.items():
                                if sk not in all_states and entity_root(sk) == entity_root(k) and entity_root(k):
                                    all_states[sk] = sv
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                        get_telemetry_sink().record_swallow("l3_procedural.declarative_consolidator.sibling_fetch", str(k), exc)
        else:
            get_all: Any = self.kv_store.get_all_states if self.kv_store is not None else None
            get_all_sync: Any = self.kv_store.get_all_sync if self.kv_store is not None else None
            if callable(get_all):
                fetched = await get_all(paged=True, limit=5000)
                all_states = dict(fetched) if fetched else {}
            elif callable(get_all_sync):
                fetched_sync = get_all_sync(paged=True, limit=5000)
                all_states = dict(fetched_sync) if fetched_sync else {}
        return all_states

    def _find_arbiter_pairs(self, candidates: list[CandidateFact]) -> list[tuple[str, str, float]]:
        arbiter_pairs: list[tuple[str, str, float]] = []
        by_root: dict[str, list[CandidateFact]] = {}
        for c in candidates:
            if c.root:
                by_root.setdefault(c.root, []).append(c)
        arbiter = ConflictArbiter()
        for _root, r_members in by_root.items():
            if len(r_members) < 2:
                continue
            for idx_a in range(len(r_members)):
                for idx_b in range(idx_a + 1, len(r_members)):
                    ca, cb = r_members[idx_a], r_members[idx_b]
                    coord_ca = EpistemicCoordinate.from_key(ca.key)
                    coord_cb = EpistemicCoordinate.from_key(cb.key)
                    if are_orthogonal_slots(coord_ca, coord_cb):
                        self._blocked_orthogonal_slots += 1
                        continue
                    try:
                        arb_res = arbiter.arbitrate(
                            key=ca.key,
                            val=str(ca.value),
                            confidence=ca.confidence,
                            existing_items={cb.key: {"value": str(cb.value), "confidence": cb.confidence}},
                        )
                        if arb_res.is_conflict or arb_res.is_belief_revision or arb_res.action == "supersede":
                            arbiter_pairs.append((ca.key, cb.key, max(0.88, float(arb_res.best_score or 0.90))))
                    except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                        get_telemetry_sink().record_swallow("l3_procedural.declarative_consolidator.arbiter_pairwise", f"{ca.key}|{cb.key}", exc)
        return arbiter_pairs

    async def _apply_cluster_supersessions(
        self,
        clusters: list[list[str]],
        by_key: dict[str, CandidateFact],
        stats: DeclarativeConsolidationStats,
    ) -> list[str]:
        superseded_pairs: list[str] = []
        for cluster in clusters:
            members = [by_key[k] for k in cluster if k in by_key]
            if len(members) < 2:
                continue
            canon = self.pick_canonical(members, precision_tensor=self.precision_tensor)
            for member in members:
                if member.key == canon.key:
                    continue
                if not await self._mark_superseded(member, canon):
                    continue
                stats.facts_superseded += 1
                superseded_pairs.append(f"{member.key}->{canon.key}")
                if self._wire_supersession_edge(member.key, canon.key, member.confidence):
                    stats.edges_wired += 1
        return superseded_pairs

    async def _consolidate_mnemosyne_wm_topics(
        self,
        candidates: list[CandidateFact],
        stats: DeclarativeConsolidationStats,
    ) -> list[str]:
        """V289: MDL consolidation of >= 3 episodic mnemosyne:wm:<topic>:<hash> records."""
        by_topic: dict[str, list[CandidateFact]] = {}
        for c in candidates:
            if not c.key.startswith("mnemosyne:wm:"):
                continue
            parts = c.key.rsplit(":", 1)
            if len(parts) != 2 or len(parts[1]) < 6:
                continue
            by_topic.setdefault(parts[0], []).append(c)
        superseded_pairs: list[str] = []
        vec_map: dict[str, np.ndarray] = {}
        topic_keys = [c.key for grp in by_topic.values() if len(grp) >= 3 for c in grp]
        if topic_keys and self.vector_store is not None and hasattr(self.vector_store, "get_vectors_by_keys_sync"):
            try:
                vec_map = self.vector_store.get_vectors_by_keys_sync(topic_keys) or {}
            except (sqlite3.Error, OSError, KeyError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
                log_event("l3_procedural.consolidator", "DEBUG", "get_vectors_by_keys_sync skipped: %s", exc)
                vec_map = {}
        for _topic, grp in by_topic.items():
            if len(grp) < 3:
                continue
            ordered = sorted(grp, key=lambda m: (m.confidence, m.timestamp, len(m.text)), reverse=True)
            canon = ordered[0]
            v_canon = vec_map.get(canon.key)
            kept_distinct = 0
            # V289-BLAS: kosinusy całej grupy jednym iloczynem macierzowym (sims_blas), bez skalarnego np.dot w pętli.
            sims = _topic_sims(v_canon, [vec_map.get(member.key) for member in ordered[1:]])
            for member, sim_v in zip(ordered[1:], sims, strict=False):
                sim = float(sim_v)
                if sim < 0.82 and kept_distinct < 1:
                    kept_distinct += 1
                    continue
                if await self._mark_superseded(member, canon):
                    stats.facts_superseded += 1
                    superseded_pairs.append(f"{member.key}->{canon.key}")
        return superseded_pairs

    async def consolidate(self, candidate_keys: set[str] | None = None) -> DeclarativeConsolidationStats:
        """Executes L0->L1->L2 + Salience GC on verified KV state."""
        start = time.perf_counter()
        stats = DeclarativeConsolidationStats()
        self._blocked_roots = 0
        if self.kv_store is None:
            stats.notes.append("no_kv_store")
            stats.duration_ms = (time.perf_counter() - start) * 1000.0
            return stats
        if candidate_keys is not None and len(candidate_keys) == 0:
            stats.duration_ms = (time.perf_counter() - start) * 1000.0
            return stats
        all_states = await self._fetch_all_states(candidate_keys)
        for idx, (key, data) in enumerate(sorted(all_states.items())):
            if idx > 0 and idx % 10 == 0:
                await asyncio.sleep(0)
            if not data:
                continue
            meta = data.get("metadata") or {}
            if not self.is_gc_eligible(str(key), data, meta, self.gc_conf_floor):
                continue
            if await self._delete_state(str(key)):
                all_states.pop(str(key), None)
                stats.gc_pruned += 1
        await self._tombstone_discourse_garbage(all_states, stats)
        candidates = self.collect_candidates(all_states)
        stats.candidates_scanned = len(candidates)
        if len(candidates) > self.fact_batch_cap:
            candidates = candidates[: self.fact_batch_cap]
            stats.truncated_by_batch_cap = True
            stats.notes.append(f"batch_cap={self.fact_batch_cap}")
        arbiter_pairs = self._find_arbiter_pairs(candidates)
        embedder = self._resolve_embedder()
        has_vec_bridge = self.vector_store is not None and hasattr(self.vector_store, "get_vectors_by_keys_sync")
        superseded_pairs: list[str] = []
        if embedder is None and not arbiter_pairs and not has_vec_bridge:
            stats.skipped_no_vectors = len(candidates)
            stats.notes.append("no_vector_embedder: L0-L2 skipped")
        else:
            by_key = {c.key: c for c in candidates}
            pairs = list(self.find_pairs(candidates, embedder)) if (embedder is not None or has_vec_bridge) else []
            existing_pair_keys = {(a, b) for a, b, _ in pairs} | {(b, a) for a, b, _ in pairs}
            for ap_a, ap_b, ap_s in arbiter_pairs:
                if (ap_a, ap_b) not in existing_pair_keys:
                    pairs.append((ap_a, ap_b, ap_s))
            stats.pairs_found = len(pairs)
            stats.roots_blocked = self._blocked_roots
            stats.orthogonal_slots_blocked = self._blocked_orthogonal_slots
            clusters = self.connected_components([c.key for c in candidates], pairs)
            stats.clusters = len(clusters)
            superseded_pairs = await self._apply_cluster_supersessions(clusters, by_key, stats)
        superseded_pairs.extend(await self._consolidate_mnemosyne_wm_topics(candidates, stats))
        stats.duration_ms = (time.perf_counter() - start) * 1000.0
        if stats.facts_superseded or stats.gc_pruned:
            pairs_preview = ",".join(
                f"{p[0]}->{p[1]}" if isinstance(p, (tuple, list)) and len(p) >= 2 else str(p)
                for p in superseded_pairs[:10]
            )
            log_event(
                "l3_procedural",
                "INFO",
                "[DeclarativeCascade] pairs=%d clusters=%d superseded=%d gc_pruned=%d roots_blocked=%d orthogonal_slots_blocked=%d superseded_pairs=%s",
                stats.pairs_found,
                stats.clusters,
                stats.facts_superseded,
                stats.gc_pruned,
                stats.roots_blocked,
                stats.orthogonal_slots_blocked,
                pairs_preview or "none",
            )
        return stats







@dataclass(slots=True)
class TransactionalDeltaTensor:
    """Odwracalna Monada Stanu (Reversible State Monad) dla atomowości"""

    tx_id: str
    record: MemoryRecord
    status: str = "PENDING"
    error: str | None = None
    applied_steps: list[str] = field(default_factory=list)

    async def _forward_write(self, auditor: MemoryAuditor, wp: Any) -> None:
        if not self.record.is_state_variable:
            if wp is not None and hasattr(wp, "commit_relation"):
                wp.commit_relation(
                    self.record.effective_subject,
                    self.record.predicate,
                    str(self.record.object),
                    confidence=self.record.confidence,
                )
            self.applied_steps.append("graph")

        if self.record.is_state_variable and auditor.kv is not None:
            subj = self.record.effective_subject
            meta = dict(self.record.metadata or {})
            src = self.record.source_type.value if hasattr(self.record.source_type, "value") else str(self.record.source_type)
            meta.update({"source_type": src, "subject": subj, "predicate": self.record.predicate, "object": str(self.record.object), "is_state_variable": True})
            if wp is not None:
                cmd = WriteCommand(
                    key=subj,
                    value=self.record.object,
                    confidence=self.record.confidence,
                    metadata=meta,
                    reason=f"monad_commit_{src}",
                    vector_record=self.record if auditor.vector_store is not None else None,
                )
                wp_cmd_async = getattr(wp, "write_command_async", None)
                wp_write = getattr(wp, "write_async", None)
                if callable(wp_cmd_async):
                    res_w = wp_cmd_async(cmd)
                    if inspect.isawaitable(res_w):
                        await res_w
                elif callable(wp_write):
                    res_w = wp_write(
                        key=subj,
                        value=self.record.object,
                        confidence=self.record.confidence,
                        metadata=meta,
                        reason=f"monad_commit_{src}",
                        vector_record=self.record if auditor.vector_store is not None else None,
                    )
                    if inspect.isawaitable(res_w):
                        await res_w
                elif callable(getattr(wp, "write_command", None)):
                    wp.write_command(cmd)
                elif callable(getattr(wp, "write", None)):
                    wp.write(
                        key=subj,
                        value=self.record.object,
                        confidence=self.record.confidence,
                        metadata=meta,
                        reason=f"monad_commit_{src}",
                        vector_record=self.record if auditor.vector_store is not None else None,
                    )
            self.applied_steps.append("kv")

        if auditor.vector_store is not None:
            self.applied_steps.append("vector")

    async def _rollback_steps(self, auditor: MemoryAuditor, sp_name: str, e: Exception) -> None:
        if "vector" in self.applied_steps and auditor.vector_store is not None:
            u_key = self.record.effective_subject if self.record.is_state_variable else self.record.triple_key
            try:
                wp = getattr(auditor, "write_path", None)
                if wp is not None and hasattr(wp, "delete_async"):
                    res_del = wp.delete_async(u_key, reason="saga_rollback")
                    if inspect.isawaitable(res_del):
                        await res_del
                elif wp is not None and hasattr(wp, "delete"):
                    wp.delete(u_key, reason="saga_rollback")
                else:
                    del_sync = getattr(auditor.vector_store, "delete_by_upsert_key_sync", None) or getattr(auditor.vector_store, "delete_by_upsert_key", None)
                    if callable(del_sync):
                        res_del = del_sync(u_key)
                        if inspect.isawaitable(res_del):
                            await res_del
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as ve_err:
                log_event("l3_procedural", "WARNING", "[TransactionalDeltaTensor] Rollback vector failed for %s: %s", u_key, ve_err)

        if "savepoint" in self.applied_steps and auditor.kv is not None and hasattr(auditor.kv, "rollback_savepoint"):
            try:
                auditor.kv.rollback_savepoint(sp_name)
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as sp_rb_err:
                log_event("l3_procedural", "WARNING", "[TransactionalDeltaTensor] Rollback savepoint failed: %s", sp_rb_err)
        elif "kv" in self.applied_steps and auditor.kv is not None:
            subj = self.record.effective_subject
            try:
                wp = getattr(auditor, "write_path", None)
                if wp is not None and hasattr(wp, "delete_async"):
                    res_del = wp.delete_async(subj, reason="monad_rollback")
                    if inspect.isawaitable(res_del):
                        await res_del
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as kv_err:
                log_event("l3_procedural", "WARNING", "[TransactionalDeltaTensor] Rollback KV failed for %s: %s", subj, kv_err)

        if "graph" in self.applied_steps and auditor.graph is not None:
            try:
                await auditor.graph.remove_edge(self.record.effective_subject, self.record.predicate, str(self.record.object))
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as g_err:
                log_event("l3_procedural", "WARNING", "[TransactionalDeltaTensor] Rollback graph remove_edge failed: %s", g_err)

        if "intent" in self.applied_steps and auditor.kv is not None:
            try:
                await auditor.kv.mark_intent_failed(self.tx_id, str(e))
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as in_err:
                log_event("l3_procedural", "WARNING", "[TransactionalDeltaTensor] Mark intent failed error: %s", in_err)
        get_telemetry_sink().log_saga_transaction(self.tx_id, "compensatory_rollback", self.applied_steps, status="rolled_back", reason=str(e))

    async def execute(self, auditor: MemoryAuditor) -> bool:
        sp_name = f"sp_{re.sub(r'[^a-zA-Z0-9_]', '_', self.tx_id)}"
        if auditor.kv is not None and hasattr(auditor.kv, "savepoint"):
            try:
                auditor.kv.savepoint(sp_name)
                self.applied_steps.append("savepoint")
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as sp_err:
                log_event("l3_procedural", "DEBUG", "Savepoint creation skipped/failed: %s", sp_err)

        await auditor.kv.create_transaction_intent(self.tx_id, self.record)
        self.applied_steps.append("intent")

        try:
            wp = getattr(auditor, "write_path", None)
            if wp is None and auditor.kv is not None:
                wp = EpistemicWritePath(kv_store=auditor.kv, graph_store=auditor.graph, vector_store=auditor.vector_store)
                auditor.write_path = wp

            await self._forward_write(auditor, wp)
            await auditor.kv.mark_intent_committed(self.tx_id)
            if "savepoint" in self.applied_steps and hasattr(auditor.kv, "release_savepoint"):
                try:
                    auditor.kv.release_savepoint(sp_name)
                except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as sp_rel_err:
                    log_event("l3_procedural", "DEBUG", "Release savepoint skipped/failed: %s", sp_rel_err)
            self.status = "COMMITTED"
            get_telemetry_sink().log_saga_transaction(self.tx_id, "atomic_write", self.applied_steps, status="committed")
            return True

        except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as e:
            self.status = "FAILED"
            self.error = str(e)
            log_event("l3_procedural", "ERROR", "[TransactionalDeltaTensor] Transaction %s failed: %s. Executing symplektic ROLLBACK-ALL.", self.tx_id, e)
            await self._rollback_steps(auditor, sp_name, e)
            raise


class MemoryAuditor:
    """ """

    SOURCE_PRIORITIES = {
        EpistemicSource.USER_EXPLICIT: 100,
        EpistemicSource.TOOL_OUTPUT: 70,
        EpistemicSource.EXTERNAL_DOC: 50,
        EpistemicSource.AGENT_INFERENCE: 30,
    }

    SOURCE_BASE_CONFIDENCE = {
        EpistemicSource.USER_EXPLICIT: 1.0,
        EpistemicSource.TOOL_OUTPUT: 0.85,
        EpistemicSource.EXTERNAL_DOC: 0.75,
        EpistemicSource.AGENT_INFERENCE: 0.60,
    }

    def __init__(
        self,
        graph_store: LadybugGraphStore,
        kv_store: VerifiedKVStore,
        vector_store: USearchVectorStore | None = None,
        calibrator: Any | None = None,
        decay_engine: SalienceDecayEngine | None = None,
        isotonic_calibrator: Any | None = None,
        write_path: Any | None = None,
    ):
        self.graph = graph_store
        self.kv = kv_store
        self.vector_store = vector_store
        # V158.1 (PILLAR II): wire the live sensing engine into the auditor's
        # decay; otherwise the salience state computed here is a static
        # phantom unconnected to the cognitive loop the rest of the system
        # is building.
        if decay_engine is not None and getattr(decay_engine, "active_sensing_engine", None) is None:
            decay_engine.active_sensing_engine = get_active_sensing_engine()
        self.decay_engine = decay_engine or SalienceDecayEngine()
        self.isotonic_calibrator = isotonic_calibrator
        self.conflict_history: deque[ConflictReport] = deque(maxlen=1000)
        self.precision_tensor = BayesianPrecisionTensor()
        self.trajectory_buffer: Any | None = None
        self.latent_buffer: Any | None = None
        self.engine: Any | None = None
        self._last_dream_res: dict[str, Any] = {}
        if write_path is not None:
            self.write_path = write_path
        else:
            self.write_path = EpistemicWritePath(
                kv_store=self.kv,
                graph_store=self.graph,
                vector_store=self.vector_store,
            )

    def run_counterfactual_dreaming(
        self,
        *,
        delta_g_threshold: float = 0.02,
        top_k: int = 5,
    ) -> dict[str, int | float | list[dict[str, str | float]]]:
        """Replays top-K painful episodes through LatentMCTSPlanner and persists preventive lessons."""
        if self.trajectory_buffer is None or not hasattr(self.trajectory_buffer, "trajectories"):
            return {"lessons_count": 0, "lessons": []}
        tb = self.trajectory_buffer
        painful: list[SurpriseEpisode] = []
        pq_path = getattr(tb, "_parquet_path", None)
        kv_db = self.kv.db_path if self.kv is not None else None
        base_dir_cand = Path(pq_path).parent if pq_path else (Path(kv_db).parent if kv_db else None)
        if base_dir_cand is not None and (base_dir_cand / "trajectories.parquet").is_file():
            try:
                lh = CognitiveLakehouse(base_dir=base_dir_cand)
                lh_rows = lh.select_high_surprise_episodes(top_k=top_k, min_pain=0.15)
                painful = [
                    SurpriseEpisode(
                        action=str(r.get("action") or "inspect"), entity=str(r.get("entity") or ""),
                        reward=float(r.get("reward", 0.0) or 0.0), uncertainty=float(r.get("uncertainty", 0.0) or 0.0),
                        actual_cost=float(r.get("actual_cost", 0.0) or 0.0),
                        prediction_error=float(r.get("prediction_error", 0.0) or 0.0),
                        pain_score=float(r.get("pain_score", 0.0) or 0.0),
                    )
                    for r in lh_rows
                ]
            except (OSError, ValueError, RuntimeError, TypeError) as lh_exc:
                log_event("l3_procedural", "DEBUG", "CognitiveLakehouse surprise query skipped: %s", lh_exc)
        if not painful:
            act_names = getattr(tb, "_action_names", None)
            rews = getattr(tb, "_rewards", None)
            uncs = getattr(tb, "_uncertainties", None)
            metas = getattr(tb, "_metadata_dicts", None)
            if isinstance(act_names, list) and act_names:
                raw_eps = [
                    SurpriseEpisode(
                        action=str(act_n or "inspect"),
                        entity=str((metas[idx] if (isinstance(metas, list) and idx < len(metas) and metas[idx]) else {}).get("entity") or ""),
                        reward=float(rews[idx]) if (isinstance(rews, list) and idx < len(rews)) else 0.0,
                        uncertainty=float(uncs[idx]) if (isinstance(uncs, list) and idx < len(uncs)) else 0.0,
                        actual_cost=float((metas[idx] if (isinstance(metas, list) and idx < len(metas) and metas[idx]) else {}).get("actual_cost", 0.0) or 0.0),
                        prediction_error=float((metas[idx] if (isinstance(metas, list) and idx < len(metas) and metas[idx]) else {}).get("prediction_error", 0.0) or 0.0),
                    )
                    for idx, act_n in enumerate(act_names)
                ]
                painful = select_priority_surprise_episodes(raw_eps, top_k=top_k)
            else:
                traj_attr = tb.trajectories
                raw_trajs = (traj_attr() if callable(traj_attr) else traj_attr) or []
                painful = select_priority_surprise_episodes(raw_trajs, top_k=top_k)
        if not painful:
            return {"lessons_count": 0, "lessons": []}

        if self.engine is not None and callable(self.engine.get_mcts_planner):
            planner = self.engine.get_mcts_planner()
        else:
            planner = LatentMCTSPlanner.create_unified(
                latent_buffer=self.latent_buffer,
                vector_store=self.vector_store,
                procedural_store=self.engine.procedural_store if self.engine is not None else None,
                kv_store=self.kv,
                engine=self.engine,
                graph_client=self.graph,
            )
        lessons: list[dict[str, Any]] = []
        g_sum = 0.0
        mcts_us_sum = 0.0
        for ep in painful:
            ent = str(ep.entity or "system:runtime").strip()
            act = str(ep.action or "inspect").strip()
            pain = float(ep.pain_score or 0.0)
            actual_g = float(ep.actual_cost or 0.5) + 0.5 * float(ep.prediction_error or 0.0)
            m_res = planner.plan(
                entity=ent,
                action=act,
                depth=2,
                n_sims=32,
                direct_hazard=min(0.90, max(0.35, pain * 0.5)),
                emit_pulse=False,
            )
            g_sum += float(getattr(m_res, "expected_free_energy_G", 0.0) or 0.0)
            mcts_us_sum += float(getattr(m_res, "mcts_latency_us", 0.0) or 0.0)
            policy = list(getattr(m_res, "optimal_policy_actions", []) or [])
            cf_action = next((a for a in policy if not str(a).startswith(f"{act}:") and str(a) != act), policy[0] if policy else f"verify:{ent}")
            raw_cf_g = getattr(m_res, "expected_free_energy_G", None)
            cf_g = float(actual_g) if raw_cf_g is None else float(raw_cf_g)
            delta_g = round(actual_g - cf_g, 4)
            if delta_g > float(delta_g_threshold) and self.write_path is not None:
                slug = re.sub(r"[^a-z0-9_]+", "_", f"{ent}_{act}".lower()).strip("_")[:48] or "episode"
                l_key = f"lesson:counterfactual:{slug}"
                l_val = (
                    f"Counterfactual sleep lesson for {ent}: replace high-cost action '{act}' "
                    f"with '{cf_action}'."
                )
                self.write_path.write_command(
                    WriteCommand(
                        key=l_key,
                        value=l_val,
                        confidence=0.92,
                        metadata={
                            "entity": ent,
                            "avoid_action": act,
                            "preferred_action": str(cf_action),
                            "counterfactual_delta_G": delta_g,
                            "delta_G": delta_g,
                            "source": "counterfactual_sleep_dream",
                        },
                        source_type="agent_inference",
                        reason="counterfactual_sleep_dreaming",
                    )
                )
                lessons.append({"key": l_key, "entity": ent, "preferred_action": str(cf_action), "delta_G": delta_g})
        n_replayed = len(painful)
        dream_out = {
            "lessons_count": len(lessons),
            "lessons": lessons,
            "replay_episodes_n": n_replayed,
            "replay_mean_G": round(g_sum / max(1, n_replayed), 6),
            "replay_mean_mcts_us": round(mcts_us_sum / max(1, n_replayed), 3),
        }
        self._last_dream_res = dream_out
        return dream_out

    def compress_episodic_clusters_mdl(
        self,
        snapshot: pa.Table,
        *,
        min_cluster_size: int = MDL_MIN_CLUSTER_SIZE,
        budget_ms: float = 500.0,
    ) -> dict[str, list[str] | float | int]:
        """V361: Consolidates redundant episodic clusters from Arrow KV snapshot via two-part MDL + MI verification."""
        if not isinstance(snapshot, pa.Table):
            raise TypeError(f"compress_episodic_clusters_mdl requires pa.Table, got {type(snapshot).__name__}")
        t0 = time.perf_counter()
        if snapshot.num_rows == 0:
            return {"schemas": [], "mdl_bits_saved": 0.0, "mdl_episodes_compressed": 0}
        key_col, val_col, conf_col, src_col = snapshot.column("key"), snapshot.column("value_json"), snapshot.column("confidence"), snapshot.column("claim_source")
        clusters: dict[str, list[dict[str, Any]]] = {}
        for i in range(snapshot.num_rows):
            k = str(key_col[i].as_py() or "").strip()
            val = decode_kv_snapshot_value(val_col[i].as_py())
            src_t = str(src_col[i].as_py() or "").strip().lower()
            if src_t in ("user_explicit", EpistemicSource.USER_EXPLICIT.value):
                continue
            if not k or not val or k.startswith(("schema:mdl:", "lesson:counterfactual:", "atlas:", "module:", "sop:")):
                continue
            parts = k.split(":")
            if len(parts) < 3:
                continue
            ns_l = parts[1].lower()
            leaf_l = parts[-1].lower()
            if not (ns_l in _EPISODIC_NS_PARTS or _EPISODIC_LEAF_RE.search(leaf_l)):
                continue
            leaf_base = re.sub(r"([_-]?(ep|obs|run|step|v|attempt)[_-]?)?\d+$", "", leaf_l).strip("_-")
            if not leaf_base or leaf_base == leaf_l:
                leaf_base = re.sub(r"[_-][a-z]?\d+[a-z0-9]*$", "", leaf_l).strip("_-")
            if not leaf_base or leaf_base == leaf_l:
                leaf_base = re.sub(r"[_-][0-9a-f]{3,}$", "", leaf_l).strip("_-")
            if not leaf_base or leaf_base == leaf_l:
                leaf_base = re.sub(r"\d+$", "", leaf_l).strip("_-") or leaf_l
            if leaf_l.startswith(("run_", "ep_", "step_", "obs_", "attempt_")):
                leaf_base = parts[-2].lower()
            cluster_id = f"{parts[0].lower()}:{ns_l}:{leaf_base}"
            clusters.setdefault(cluster_id, []).append({
                "key": k, "value": val, "confidence": float(conf_col[i].as_py() or 0.0), "access_count": 0,
            })

        total_bits_saved = 0.0
        schemas_written: list[str] = []
        clone_queues: list[list[str]] = []
        instance_links: list[CausalEdge] = []
        encoder = self.vector_store.encoder if self.vector_store is not None else None

        for cid, members in clusters.items():
            # V353-C1: twarda posadzka rozmiaru klastra - nizszy argument nie pozwala
            # skompresowac pary roznych faktow.
            eff_min_cluster = max(MDL_MIN_CLUSTER_SIZE, int(min_cluster_size))
            if len(members) < eff_min_cluster:
                continue
            texts = [f"{m['key']}: {m.get('value', '')}" for m in members]
            ranked = sorted(
                members,
                key=lambda m: (
                    float(m.get("confidence", 0.0) or 0.0),
                    int(m.get("access_count", 0) or 0),
                    len(str(m.get("value", ""))),
                ),
                reverse=True,
            )
            rep = ranked[0]
            rep_val = str(rep.get("value") or "").strip()
            summary = f"MDL schema ({len(members)} episodes): {rep_val[:140]}"
            mdl_info = compute_two_part_mdl(texts, summary)
            saved = float(mdl_info.get("bits_saved", 0.0))
            if saved <= 0.0:
                continue
            # V353-C1: jawna weryfikacja podobienstwa semantycznego przed jakaikolwiek
            # destrukcja - bez encodera deterministyczny Jaccard tokow, z encoderem
            # ponizej dochodzi jeszcze test MI. Klaster bez podobienstwa nie jest kasowany.
            _rep_toks = set(re.findall(r"\w+", rep_val.lower()))
            _member_sims: list[float] = []
            for _m in ranked[1:]:
                _toks = set(re.findall(r"\w+", str(_m.get("value") or "").lower()))
                if _toks and _rep_toks:
                    _member_sims.append(len(_rep_toks & _toks) / len(_rep_toks | _toks))
            if not _member_sims or (sum(_member_sims) / len(_member_sims)) < MDL_MIN_SEMANTIC_SIMILARITY:
                continue
            if encoder is not None and hasattr(encoder, "encode_batch"):
                try:
                    sample_texts = [str(m.get("value") or "") for m in ranked[:12]]
                    vecs = np.asarray(encoder.encode_batch(sample_texts + [summary]), dtype=np.float64)
                    if vecs.ndim == 2 and vecs.shape[0] >= 3:
                        mi_chk = verify_schema_query_mi(vecs[:-1], vecs[-1], min_retention=0.65)
                        if not mi_chk.get("passed", True):
                            continue
                except (RuntimeError, ValueError, TypeError, AttributeError) as mi_exc:
                    # V353-C1: niewykonany test MI NIE moze cichaczem przepuscic kompresji.
                    log_event("l3_procedural", "WARNING", "MDL MI check failed, cluster %s kept uncompressed: %s", cid, mi_exc)
                    continue
            if self.write_path is not None:
                slug = re.sub(r"[^a-z0-9_]+", "_", cid.lower()).strip("_")[:56]
                s_key = f"schema:mdl:{slug}"
                s_conf = round(min(0.98, max(resolve_confidence(m.get("confidence"), default=0.8) for m in members)), 4)
                w_res = self.write_path.write_command(
                    WriteCommand(
                        key=s_key,
                        value=summary,
                        confidence=s_conf,
                        metadata={
                            "cluster_id": cid,
                            "member_keys": [m["key"] for m in ranked[:16]],
                            "mdl_bits_saved": saved,
                        },
                        source_type="agent_inference",
                        reason="mdl_schema_compression",
                    )
                )
                if w_res.status != "rejected":
                    total_bits_saved += saved
                    schemas_written.append(s_key)
                    instance_links.append(
                        CausalEdge(
                            source=str(rep["key"]),
                            predicate="INSTANCE_OF",
                            target=s_key,
                            weight=max(0.0, min(1.0, float(s_conf))),
                        )
                    )
                    clone_queues.append([str(m["key"]) for m in ranked[1:]])

        if instance_links and self.write_path is not None and hasattr(self.write_path, "commit_relations_batch"):
            self.write_path.commit_relations_batch(instance_links)

        compressed_count = 0
        if clone_queues and self.write_path is not None and hasattr(self.write_path, "delete"):
            max_len = max((len(q) for q in clone_queues), default=0)
            for idx in range(max_len):
                if (time.perf_counter() - t0) * 1000.0 >= float(budget_ms):
                    break
                for q in clone_queues:
                    if idx >= len(q):
                        continue
                    if (time.perf_counter() - t0) * 1000.0 >= float(budget_ms):
                        break
                    d_res = self.write_path.delete(q[idx], reason="mdl_episodic_compression", force=True)
                    if hasattr(d_res, "get") and d_res.get("deleted"):
                        compressed_count += 1

        return {
            "schemas": schemas_written,
            "mdl_bits_saved": round(total_bits_saved, 2),
            "mdl_episodes_compressed": compressed_count,
        }

    async def recover_dangling_transactions(self) -> int:
        """
        Odzyskiwanie po awarii (Crash Recovery):
        Przeszukuje wiszące intencje w stanie PENDING i dokonuje ich kompensacji/naprawy.
        """
        dangling = await self.kv.get_dangling_intents()
        recovered_count = 0
        for tx in dangling:
            tx_id = tx["tx_id"]
            # Próba kompensacji w grafie
            try:
                await self.graph.remove_edge(tx["subject"], tx["predicate"], tx["object"])
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as exc:
                log_event("l3_procedural", "DEBUG", "Crash recovery remove_edge ignored in graph for tx %s: %s", tx_id, exc)
            await self.kv.mark_intent_failed(tx_id, "recovered_after_crash")
            recovered_count += 1
        return recovered_count

    async def run_sleep_cycle_consolidation(
        self,
        touched_keys: set[str] | None = None,
        *,
        dream_top_k: int = 5,
    ) -> SleepCycleReceipt:
        """Nocna konsolidacja wiedzy (Sleep Phase) — zwraca zamrożony ``SleepCycleReceipt``."""
        start_t = time.perf_counter()
        stats = ConsolidationStats()

        if touched_keys is not None and len(touched_keys) == 0:
            return SleepCycleReceipt(
                status="idempotent_noop",
                duration_ms=(time.perf_counter() - start_t) * 1000.0,
            )

        # 1. Odzyskanie ewentualnych wiszących transakcji
        await self.recover_dangling_transactions()

        # 2. Czyszczenie osieroconych węzłów w grafie (GC)
        pruned_orphans = await self.graph.garbage_collect_orphans()
        stats.orphaned_nodes_gc = pruned_orphans

        # 2b. V198 (F-21 / R23): GC przeterminowanych przestrzeni probe:* i session_tmp:*
        purge_eph = self.kv.purge_ephemeral_namespaces if self.kv is not None else None
        if callable(purge_eph):
            try:
                purged_eph = await purge_eph(
                    max_age_s=3600.0,
                    graph_store=self.graph,
                    vector_store=self.vector_store,
                )
                if isinstance(purged_eph, (int, float)) and purged_eph > 0:
                    log_event("l3_procedural", "INFO", "Sleep cycle purged %d ephemeral records", purged_eph)
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as eph_exc:
                log_event("l3_procedural", "DEBUG", "Sleep ephemeral GC note: %s", eph_exc)

        # 3. Inkrementalna synchronizacja od nrem_watermark (O(1) względem rozmiaru bazy, twardy limit NREM_MAX_CANDIDATES_PER_CYCLE)
        nrem_wm: float | None = None
        if touched_keys is None and self.kv is not None and hasattr(self.kv, "get_sync"):
            try:
                wm_row = self.kv.get_sync("atlas:nrem_watermark")
                if wm_row and wm_row.get("value") is not None:
                    nrem_wm = float(wm_row["value"])
            except (sqlite3.Error, ValueError, TypeError) as wm_err:
                log_event("l3_procedural", "DEBUG", "nrem_watermark read fallback: %s", wm_err)

        kv_store = self.kv
        get_candidates = kv_store.get_salience_candidates if kv_store is not None else None
        export_arrow = getattr(kv_store, "export_snapshot_arrow", None) if kv_store is not None else None
        snapshot_tbl: pa.Table | None = None
        candidates: list[dict[str, Any]] = []
        if touched_keys is None and callable(export_arrow):
            raw_tbl = export_arrow(limit=NREM_MAX_CANDIDATES_PER_CYCLE * 2)
            filtered_tbl = filter_kv_snapshot_arrow(raw_tbl, min_ts=nrem_wm)
            if filtered_tbl.num_rows > NREM_MAX_CANDIDATES_PER_CYCLE:
                order = pc.sort_indices(filtered_tbl, sort_keys=[("timestamp", "descending")])[:NREM_MAX_CANDIDATES_PER_CYCLE]
                filtered_tbl = filtered_tbl.take(order)
            snapshot_tbl = filtered_tbl
            if filtered_tbl.num_rows > 0:
                k_c, v_c, c_c, s_c, t_c = filtered_tbl.column("key"), filtered_tbl.column("value_json"), filtered_tbl.column("confidence"), filtered_tbl.column("claim_source"), filtered_tbl.column("timestamp")
                candidates = [
                    {
                        "key": str(k_c[i].as_py()), "value": decode_kv_snapshot_value(v_c[i].as_py()),
                        "confidence": float(c_c[i].as_py()), "source_type": str(s_c[i].as_py()),
                        "timestamp": float(t_c[i].as_py()), "last_accessed": float(t_c[i].as_py()),
                        "importance_score": 0.5, "access_count": 0,
                    }
                    for i in range(filtered_tbl.num_rows)
                ]
        elif callable(get_candidates):
            if touched_keys is not None:
                c_coro = get_candidates(list(touched_keys))
            else:
                try:
                    c_coro = get_candidates(None, since_timestamp=nrem_wm, limit=NREM_MAX_CANDIDATES_PER_CYCLE)
                except TypeError as sig_err:
                    log_event("l3_procedural", "DEBUG", "get_salience_candidates legacy signature fallback: %s", sig_err)
                    c_coro = get_candidates(None)
            res = await c_coro if asyncio.iscoroutine(c_coro) else c_coro
            if isinstance(res, list):
                candidates = [
                    c for c in res
                    if c and not str(c.get("key") or "").startswith(
                        ("atlas:", "module:", "sop:", "sleep-", "watermark:", "schema:mdl:")
                    )
                ]
        if len(candidates) > NREM_MAX_CANDIDATES_PER_CYCLE:
            candidates.sort(
                key=lambda c: float(c.get("last_accessed") or c.get("timestamp") or 0.0),
                reverse=True,
            )
            candidates = candidates[:NREM_MAX_CANDIDATES_PER_CYCLE]
        stats.records_analyzed = snapshot_tbl.num_rows if snapshot_tbl is not None else len(candidates)

        if candidates:
            # V353-Ncv: JEDNA materializacja kolumn numerycznych (zip+fromiter) zamiast np.array(list-compr .get()).
            n_cand = len(candidates)
            conf_raws, imp_raws, acc_raws, last_raws, src_flags = zip(
                *(
                    (
                        resolve_confidence(c.get("confidence"), default=MISSING_CONFIDENCE_DEFAULT),
                        float(c.get("importance_score", 0.5)),
                        float(c.get("access_count", 0)),
                        float(c.get("last_accessed", c.get("timestamp", 0.0))),
                        c.get("source_type") in ("user_explicit", EpistemicSource.USER_EXPLICIT.value),
                    )
                    for c in candidates
                ),
                strict=True,
            )
            confs = np.fromiter(conf_raws, dtype=np.float32, count=n_cand)
            imps = np.fromiter(imp_raws, dtype=np.float32, count=n_cand)
            accs = np.fromiter(acc_raws, dtype=np.float32, count=n_cand)
            last_accs = np.fromiter(last_raws, dtype=np.float64, count=n_cand)

            # Sprawdzenie ochrony: flaga user_explicit z wysokim confidence >= 0.99 (wektorowo, bez pętli)
            is_protected = np.fromiter(src_flags, dtype=bool, count=n_cand) & (confs >= 0.99)

            now = time.time()
            mdl_consolidated_cnt = 0
            mdl_pruned_cnt = 0
            mdl_comp_ratio = 0.0
            if self.decay_engine is not None and hasattr(self.decay_engine, "evaluate_metabolism_batch"):
                mdl_res = self.decay_engine.evaluate_metabolism_batch(candidates, current_time=now, protect_persistent=True)
                decisions = mdl_res.get("decisions", [])
                decay_prune = np.array([d == "prune" for d in decisions], dtype=bool)
                mdl_consolidated_cnt = int(mdl_res.get("consolidate_count", 0) or 0)
                mdl_pruned_cnt = int(mdl_res.get("prune_count", 0) or 0)
                mdl_comp_ratio = float(mdl_res.get("compression_ratio", 0.0) or 0.0)
            elif type(self.decay_engine) is SalienceDecayEngine:
                salience_scores = self.decay_engine.compute_salience_batch(
                    timestamps=last_accs,
                    confidences=confs,
                    access_counts=accs,
                    importances=imps,
                    current_time=now,
                )
                decay_prune = salience_scores < self.decay_engine.prune_threshold
            elif self.decay_engine is not None and hasattr(self.decay_engine, "should_prune"):
                decay_prune = np.zeros(len(candidates), dtype=bool)
                for idx, c in enumerate(candidates):
                    source_str = c.get("source_type", "agent_inference")
                    try:
                        source = EpistemicSource(source_str)
                    except ValueError as exc:
                        log_event("cognition.sleep_pipeline", "WARNING", "Unknown epistemic source_type %r: %s", source_str, exc)
                        source = EpistemicSource.AGENT_INFERENCE
                    rec_for_decay = MemoryRecord(
                        subject=c["key"],
                        predicate=str(c.get("predicate", "state_value")),
                        object=str(c.get("value", "")),
                        confidence=confs[idx],
                        timestamp=float(c.get("timestamp", 0.0)),
                        is_state_variable=False,
                        source_type=source,
                        importance_score=imps[idx],
                        access_count=int(accs[idx]),
                        last_accessed=float(last_accs[idx]),
                    )
                    if self.decay_engine.should_prune(rec_for_decay):
                        decay_prune[idx] = True
            else:
                decay_prune = np.zeros(len(candidates), dtype=bool)

            stats.mdl_consolidated = mdl_consolidated_cnt
            stats.mdl_pruned = mdl_pruned_cnt
            stats.mdl_compression_ratio = mdl_comp_ratio

            # V353-C1: twardy prog jakosci (SALIENCE_HARD_FLOOR) + realny rozpad (decay_prune).
            # Wczesniej: wzgledna gilotyna kwantylowa, ktora kasowala cala partie zdrowych
            # faktow, gdy partie byly jednolite co do pewnosci.
            q_cut = SALIENCE_HARD_FLOOR
            low_conf_prune = confs < q_cut
            prune_mask = (~is_protected) & (low_conf_prune | decay_prune)

            for idx, c in enumerate(candidates):
                if prune_mask[idx]:
                    key = c["key"]
                    val = str(c.get("value", ""))
                    if self.write_path is not None:
                        await self.write_path.delete_async(key, reason="salience_gc_prune")
                    if hasattr(self.graph, "remove_edge"):
                        try:
                            await self.graph.remove_edge(key, "state_value", val)
                        except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as exc:
                            log_event("l3_procedural", "DEBUG", "Graph remove_edge ignored during Salience GC: %s", exc)
                    stats.pruned_stale_facts += 1
                    stats.decayed_pruned_records += 1

        if stats.pruned_stale_facts > 0:
            extra_orphans = await self.graph.garbage_collect_orphans()
            stats.orphaned_nodes_gc += extra_orphans

        # V66 (audyt §3B): faza 4 — deklaratywna kaskada snu L0→L1→L2 + Salience GC.
        # Nie-fatalna: awaria kaskady nie wywraca cyklu snu (proceduralna część i
        # stary decay-GC już zakończyły pracę); wynik meldowany w statystykach.
        try:
            consolidator = DeclarativeConsolidator(
                kv_store=self.kv,
                graph_store=self.graph,
                vector_store=self.vector_store,
                write_path=self.write_path,
            )
            bounded_keys = touched_keys if touched_keys is not None else {
                str(c["key"]) for c in candidates if hasattr(c, "get") and c.get("key")
            }
            dcs = await consolidator.consolidate(candidate_keys=bounded_keys)
            stats.facts_superseded = dcs.facts_superseded
            stats.consolidated_records = max(
                int(stats.consolidated_records or 0),
                int(dcs.facts_superseded) + int(dcs.gc_pruned) + int(stats.pruned_stale_facts),
            )
            stats.declarative_pairs_found = dcs.pairs_found
            stats.declarative_clusters = dcs.clusters
            stats.declarative_roots_blocked = dcs.roots_blocked
            stats.declarative_orthogonal_slots_blocked = getattr(dcs, "orthogonal_slots_blocked", 0)
            stats.declarative_edges_wired = dcs.edges_wired
            stats.declarative_gc_pruned = dcs.gc_pruned
        except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as dc_err:
            log_event("l3_procedural", "WARNING", "V66 declarative cascade failed (non-fatal): %s", dc_err)

        # FINDING-072: Checkpoint WAL do plików bazodanowych po cyklu konsolidacji snu
        dream_res = self.run_counterfactual_dreaming(top_k=max(5, int(dream_top_k)))
        stats.counterfactual_lessons_count = int(dream_res.get("lessons_count", 0) or 0)
        if candidates:
            mdl_tbl = snapshot_tbl if snapshot_tbl is not None else kv_rows_to_arrow(candidates)
            mdl_schema_res = self.compress_episodic_clusters_mdl(mdl_tbl)
            if not mdl_schema_res.get("schemas") and touched_keys is None:
                if callable(export_arrow):
                    full_ep_tbl = filter_kv_snapshot_arrow(export_arrow(limit=NREM_MAX_CANDIDATES_PER_CYCLE), key_predicate=_is_episodic_key)
                    if full_ep_tbl.num_rows >= MDL_MIN_CLUSTER_SIZE:
                        mdl_schema_res = self.compress_episodic_clusters_mdl(full_ep_tbl)
                elif callable(get_candidates):
                    try:
                        full_ep_raw = get_candidates(None, since_timestamp=None, limit=NREM_MAX_CANDIDATES_PER_CYCLE)
                    except TypeError:
                        full_ep_raw = get_candidates(None)
                    full_ep_rows = await full_ep_raw if asyncio.iscoroutine(full_ep_raw) else full_ep_raw
                    if isinstance(full_ep_rows, list) and full_ep_rows:
                        full_ep_tbl = filter_kv_snapshot_arrow(kv_rows_to_arrow(full_ep_rows), key_predicate=_is_episodic_key)
                        if full_ep_tbl.num_rows >= MDL_MIN_CLUSTER_SIZE:
                            mdl_schema_res = self.compress_episodic_clusters_mdl(full_ep_tbl)
            stats.mdl_bits_saved = float(mdl_schema_res.get("mdl_bits_saved", 0.0) or 0.0)
            n_schemas = len(mdl_schema_res.get("schemas", []))
            n_comp = int(mdl_schema_res.get("mdl_episodes_compressed", 0) or 0)
            stats.mdl_schemas_baked = n_schemas
            stats.mdl_episodes_compressed = n_comp
            stats.compacted_episodes += n_schemas + n_comp
            stats.consolidated_records = max(int(stats.consolidated_records or 0), n_comp + int(stats.pruned_stale_facts or 0))

        if hasattr(self.kv, "checkpoint_wal_sync"):
            try:
                await asyncio.to_thread(self.kv.checkpoint_wal_sync, truncate=True)
            except (sqlite3.Error, RuntimeError, OSError, ValueError, KeyError) as cp_err:
                log_event("l3_procedural", "DEBUG", "WAL checkpoint during sleep consolidation error: %s", cp_err)

        if touched_keys is None and candidates:
            max_ts = max(float(c.get("timestamp") or 0.0) for c in candidates)
            if max_ts > (nrem_wm or 0.0) + 1e-6:
                if self.write_path is not None and hasattr(self.write_path, "persist_internal_metadata"):
                    try:
                        self.write_path.persist_internal_metadata(
                            "atlas:nrem_watermark",
                            max_ts,
                            metadata={"system": True, "subsystem": "l3_procedural.sleep"},
                            reason="nrem_watermark_advance",
                        )
                    except (sqlite3.Error, RuntimeError, OSError, ValueError, TypeError) as wm_adv_err:
                        log_event("l3_procedural", "DEBUG", "nrem_watermark advance failed: %s", wm_adv_err)
                elif self.kv is not None and hasattr(self.kv, "set_internal_metadata_sync"):
                    try:
                        self.kv.set_internal_metadata_sync(
                            "atlas:nrem_watermark",
                            max_ts,
                            metadata={"system": True, "subsystem": "l3_procedural.sleep"},
                            reason="nrem_watermark_advance",
                        )
                    except (sqlite3.Error, RuntimeError, OSError, ValueError, TypeError) as wm_adv_err:
                        log_event("l3_procedural", "DEBUG", "nrem_watermark advance failed: %s", wm_adv_err)

        stats.duration_ms = (time.perf_counter() - start_t) * 1000.0
        if self.engine is not None and stats.status != "idempotent_noop":
            try:
                self.engine.sleep_cycles_completed = int(self.engine.sleep_cycles_completed) + 1
                self.engine.last_sleep_ts = time.time()
            except (AttributeError, TypeError, ValueError) as sleep_counter_exc:
                log_event("l3_procedural", "WARNING", "Failed updating sleep-cycle counters: %s", sleep_counter_exc)
        return SleepCycleReceipt(
            status=str(stats.status or "ok"),
            mdl_bits_saved=float(stats.mdl_bits_saved or 0.0), mdl_schemas_baked=int(stats.mdl_schemas_baked or 0),
            mdl_episodes_compressed=int(stats.mdl_episodes_compressed or 0), consolidated_records=int(stats.consolidated_records or 0),
            records_analyzed=int(stats.records_analyzed or 0), pruned_stale_facts=int(stats.pruned_stale_facts or 0),
            compacted_episodes=int(stats.compacted_episodes or 0), orphaned_nodes_gc=int(stats.orphaned_nodes_gc or 0),
            facts_superseded=int(stats.facts_superseded or 0), duration_ms=float(stats.duration_ms or 0.0),
            details={
                "decayed_pruned_records": int(stats.decayed_pruned_records or 0), "declarative_pairs_found": int(stats.declarative_pairs_found or 0),
                "declarative_clusters": int(stats.declarative_clusters or 0), "declarative_roots_blocked": int(stats.declarative_roots_blocked or 0),
                "declarative_orthogonal_slots_blocked": int(stats.declarative_orthogonal_slots_blocked or 0), "declarative_edges_wired": int(stats.declarative_edges_wired or 0),
                "declarative_gc_pruned": int(stats.declarative_gc_pruned or 0), "counterfactual_lessons_count": int(stats.counterfactual_lessons_count or 0),
                "mdl_consolidated": int(stats.mdl_consolidated or 0), "mdl_pruned": int(stats.mdl_pruned or 0),
                "mdl_compression_ratio": float(stats.mdl_compression_ratio or 0.0),
            },
        )


def run_self_introspective_sleep_gate(
    lakehouse: CognitiveLakehouse,
    engine: Any,
    active_sensing: Any,
    *,
    pid: int | None = None,
    prev_window_stats: Mapping[str, str | int | float | bool | None] | None = None,
    prev_topology_matrix: np.ndarray | None = None,
    curr_topology_matrix: np.ndarray | None = None,
    state_df_override: Any | None = None,
) -> dict[str, str | int | float | bool | dict[str, int | float | bool | str] | None]:
    """V356: Self-Introspective Sleep Gate using CognitiveLakehouse + POT GW + MinCovDet + ADF/KPSS + VoC/JEPA."""
    gw_topology_drift = 0.0
    if prev_topology_matrix is not None and curr_topology_matrix is not None:
        gw_topology_drift = float(
            compute_gromov_wasserstein_alignment(prev_topology_matrix, curr_topology_matrix).get("gw_dist", 0.0) or 0.0
        )

    df = (
        state_df_override
        if state_df_override is not None
        else lakehouse.extract_self_introspection_window(pid=pid, max_rows=512)
    )
    if df is not None and hasattr(df, "columns") and "free_energy_F" not in df.columns and "free_energy_nats" in df.columns:
        df = df.with_columns(pl.col("free_energy_nats").cast(pl.Float64).alias("free_energy_F"))

    n_rows = int(getattr(df, "height", 0) or 0)
    gw_bonus = min(0.80, 2.5 * gw_topology_drift) if gw_topology_drift > 0.05 else 0.0
    if n_rows < 6:
        gmm_empty = fit_regime_boundaries_gmm_bic(np.empty((0, 1), dtype=np.float64))
        gw_drift = bool(gw_topology_drift > 0.05)
        return {
            "status": "insufficient_data", "samples": n_rows, "drift_detected": gw_drift,
            "wasserstein_drift": 0.0, "gw_topology_drift": round(gw_topology_drift, 8),
            "mcd_outlier_frac": 0.0, "psi": 0.0, "adf_p": 1.0, "kpss_p": 1.0,
            "voc_spearman": 0.0, "jepa_mean_cos": 1.0, "coh_delta": 0.0,
            "replay_top_k": 24 if gw_drift else 5,
            "mala_temp_scale": round(min(2.5, 1.0 + gw_bonus), 4) if gw_drift else 1.0,
            "gmm_regime_thresholds": gmm_empty,
        }

    def _col_arr(col_name: str, default_val: float = np.nan) -> np.ndarray:
        """Kolumnowe czytanie liczbowego okna introspekcji (Polars -> Arrow -> NumPy, bez materializacji wierszy)."""
        if df is not None and col_name in df.columns:
            return np.asarray(df[col_name].to_arrow().to_numpy(zero_copy_only=False), dtype=np.float64)
        return np.full(n_rows, default_val, dtype=np.float64)

    f_raw = _col_arr("free_energy_F", np.nan)
    f_valid = f_raw[np.isfinite(f_raw)]
    if f_valid.size < 6:
        gmm_small = fit_regime_boundaries_gmm_bic(f_valid)
        gw_drift = bool(gw_topology_drift > 0.05)
        return {
            "status": "insufficient_free_energy",
            "samples": int(f_valid.size),
            "drift_detected": gw_drift,
            "wasserstein_drift": 0.0,
            "gw_topology_drift": round(gw_topology_drift, 8),
            "mcd_outlier_frac": 0.0,
            "psi": 0.0,
            "replay_top_k": 24 if gw_drift else 5,
            "mala_temp_scale": round(min(2.5, 1.0 + gw_bonus), 4) if gw_drift else 1.0,
            "gmm_regime_thresholds": gmm_small,
        }

    mid = max(2, int(f_valid.size) // 2)
    prev_f = f_valid[:mid]
    curr_f = f_valid[mid:]
    w_dist = float(wasserstein_distance(prev_f, curr_f)) if (prev_f.size > 0 and curr_f.size > 0) else 0.0

    lo, hi = float(np.min(f_valid)), float(np.max(f_valid))
    psi = 0.0
    if hi > lo + 1e-9 and prev_f.size > 0 and curr_f.size > 0:
        edges = np.linspace(lo, hi, 6)
        p_cnt, _ = np.histogram(prev_f, bins=edges)
        q_cnt, _ = np.histogram(curr_f, bins=edges)
        p_prob = (p_cnt.astype(np.float64) + 1e-6) / max(1e-9, float(np.sum(p_cnt)) + 5e-6)
        q_prob = (q_cnt.astype(np.float64) + 1e-6) / max(1e-9, float(np.sum(q_cnt)) + 5e-6)
        psi = float(np.sum((q_prob - p_prob) * np.log(q_prob / p_prob)))

    adf_p = 0.0
    kpss_p = 0.5
    nonstationary = False
    if f_valid.size >= 8 and float(np.std(f_valid)) > 1e-8:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                adf_p = float(adfuller(f_valid, autolag="AIC")[1])
            except (ValueError, np.linalg.LinAlgError) as adf_exc:
                log_event("l3_procedural", "DEBUG", "Introspection adfuller test skipped: %s", adf_exc)
                adf_p = 0.5
            try:
                kpss_p = float(kpss(f_valid, regression="c", nlags="auto")[1])
            except (ValueError, np.linalg.LinAlgError) as kpss_exc:
                log_event("l3_procedural", "DEBUG", "Introspection kpss test skipped: %s", kpss_exc)
                kpss_p = 0.5
        nonstationary = bool(adf_p > 0.05 or kpss_p < 0.05)

    u_ep = _col_arr("u_epist_nats", np.nan)
    u_co = _col_arr("u_contra_nats", np.nan)
    sims = _col_arr("mcts_simulations", np.nan)
    u_tot = np.where(np.isfinite(u_ep), u_ep, 0.0) + np.where(np.isfinite(u_co), u_co, 0.0)
    voc_mask = np.isfinite(sims) & (np.isfinite(u_ep) | np.isfinite(u_co))
    voc_rho = 0.0
    if int(np.sum(voc_mask)) >= 4:
        u_s, sims_s = u_tot[voc_mask], sims[voc_mask]
        if float(np.std(u_s)) > 1e-8 and float(np.std(sims_s)) > 1e-8:
            rho_val = float(spearmanr(u_s, sims_s)[0])
            if math.isfinite(rho_val):
                voc_rho = rho_val

    j_raw = _col_arr("jepa_divergence", np.nan)
    j_valid = j_raw[np.isfinite(j_raw)]
    if j_valid.size >= 4:
        j_mid = max(1, int(j_valid.size) // 2)
        jepa_mean_cos = float(np.mean(1.0 - j_valid[j_mid:]))
    else:
        jepa_mean_cos = 1.0

    c_bef = _col_arr("coh_l0_l1_before", np.nan)
    c_aft = _col_arr("coh_l0_l1_after", np.nan)
    c_mask = np.isfinite(c_bef) & np.isfinite(c_aft)
    coh_delta = float(np.mean(c_aft[c_mask] - c_bef[c_mask])) if np.any(c_mask) else 0.0

    # V356: MinCovDet (robust Mahalanobis D^2 vs chi2) w oknie introspikcji snu
    mcd_outlier_frac = 0.0
    mcd_anomaly: dict[str, Any] | None = None
    mat_raw = np.column_stack([
        f_raw,
        np.where(np.isfinite(j_raw), j_raw, 0.0),
        _col_arr("effective_rank", 1.0),
        _col_arr("ttt_step_energy", 0.0),
    ])
    mat_valid = mat_raw[np.all(np.isfinite(mat_raw), axis=1)]
    if mat_valid.shape[0] >= 12 and float(np.min(np.std(mat_valid, axis=0))) > 1e-6:
        p_dim = mat_valid.shape[1]
        chi2_thr = float(chi2.ppf(0.999, df=p_dim))
        try:
            cov_est = MinCovDet(random_state=42).fit(mat_valid)
            d2_arr = np.asarray(cov_est.mahalanobis(mat_valid), dtype=np.float64)
        except (ValueError, np.linalg.LinAlgError) as mcd_exc:
            log_event("l3_procedural", "DEBUG", "MinCovDet covariance fallback to LedoitWolf: %s", mcd_exc)
            cov_est = LedoitWolf(store_precision=True).fit(mat_valid)
            d2_arr = np.asarray(cov_est.mahalanobis(mat_valid), dtype=np.float64)
        finite_d2 = d2_arr[np.isfinite(d2_arr)]
        if finite_d2.size > 0:
            scale = max(1.0, float(np.median(finite_d2)) / max(1e-6, float(chi2.ppf(0.5, df=p_dim))))
            d2_cal = finite_d2 / scale
            m_sub = max(p_dim + 2, (mat_valid.shape[0] + p_dim + 1) // 2)
            f_thr = float(p_dim) * float(f_dist.ppf(0.999, dfn=p_dim, dfd=max(2, m_sub - p_dim)))
            eff_thr = max(chi2_thr, f_thr) if isinstance(cov_est, MinCovDet) else chi2_thr
            mcd_outlier_frac = float(np.mean(d2_cal > eff_thr))
            if (
                mcd_outlier_frac > 0.0
                and active_sensing is not None
                and hasattr(active_sensing, "evaluate_multivariate_state_anomaly")
            ):
                worst_idx = int(np.argmax(np.where(np.isfinite(d2_arr), d2_arr, -1.0)))
                mcd_anomaly = active_sensing.evaluate_multivariate_state_anomaly(
                    mat_valid[worst_idx], mat_valid, entity="self:introspection"
                )

    gmm_res = fit_regime_boundaries_gmm_bic(f_valid)
    if gmm_res.get("best_k", 1) >= 2 and float(gmm_res.get("high_threshold", 0.0)) >= 0.45 and engine is not None:
        engine._regime_thresholds = (float(gmm_res["low_threshold"]), float(gmm_res["high_threshold"]))

    drift_detected = bool(
        (w_dist > 0.12)
        or (psi > 0.20)
        or (jepa_mean_cos < 0.45)
        or (voc_rho < 0.0)
        or (nonstationary and w_dist > 0.06)
        or (gw_topology_drift > 0.05)
        or (mcd_outlier_frac > 0.0)
    )
    if prev_window_stats:
        prev_cos = float(prev_window_stats.get("jepa_mean_cos", 1.0) or 1.0)
        if prev_cos - jepa_mean_cos > 0.20:
            drift_detected = True

    base_k = 24 if drift_detected else (12 if w_dist > 0.06 else 5)
    mcd_k_bonus = max(1, int(round(32.0 * min(1.0, mcd_outlier_frac)))) if mcd_outlier_frac > 0.0 else 0
    replay_top_k = min(48, base_k + mcd_k_bonus)
    mcd_temp_bonus = min(0.50, 1.5 * mcd_outlier_frac) if mcd_outlier_frac > 0.0 else 0.0
    mala_temp_scale = (
        round(
            min(
                2.5,
                1.0 + 1.2 * w_dist + (0.42 if jepa_mean_cos < 0.45 else 0.0) + gw_bonus + mcd_temp_bonus,
            ),
            4,
        )
        if drift_detected
        else 1.0
    )

    if drift_detected and active_sensing is not None and hasattr(active_sensing, "open_inquiry"):
        active_sensing.open_inquiry(
            EpistemicInquiryEnvelope(
                inquiry_id="introspection_latest",
                uncertainty_type="EPISTEMIC_GAP",
                missing_or_conflicting_entities=("self:introspection",),
                expected_info_gain_nats=min(2.0, 0.5 + w_dist + gw_topology_drift + mcd_outlier_frac),
                disambiguating_probe=(
                    f"self_introspection:drift_w={w_dist:.3f}:gw={gw_topology_drift:.3f}:mcd={mcd_outlier_frac:.3f}"
                ),
                query=(
                    f"Self-introspection detected regime drift "
                    f"(W={w_dist:.3f}, GW={gw_topology_drift:.3f}, MCD={mcd_outlier_frac:.3f}, "
                    f"PSI={psi:.3f}, jepa_cos={jepa_mean_cos:.3f}, voc_rho={voc_rho:.3f})"
                ),
                created_at=time.time(),
            )
        )

    return {
        "status": "ok",
        "samples": int(f_valid.size),
        "drift_detected": drift_detected,
        "wasserstein_drift": round(w_dist, 6),
        "gw_topology_drift": round(gw_topology_drift, 8),
        "mcd_outlier_frac": round(mcd_outlier_frac, 6),
        "mcd_anomaly": mcd_anomaly,
        "psi": round(psi, 6),
        "adf_p": round(adf_p, 6),
        "kpss_p": round(kpss_p, 6),
        "voc_spearman": round(voc_rho, 6),
        "jepa_mean_cos": round(jepa_mean_cos, 6),
        "coh_delta": round(coh_delta, 6),
        "replay_top_k": int(replay_top_k),
        "mala_temp_scale": float(mala_temp_scale),
        "gmm_regime_thresholds": gmm_res,
    }


def enrich_sleep_telemetry(
    sleep_extra: dict[str, int | float | bool | str],
    stats: Any,
    intro_res: Mapping[str, str | int | float | bool | dict[str, int | float | bool | str] | None] | None,
    causal_res: Mapping[str, str | int | float | bool | dict[str, int | float | bool | str] | None] | None,
) -> dict[str, int | float | bool | str]:
    """Populates L4 GMM-BIC, MinCovDet/GW sleep scaling, latent confounder, and MDL counts into ops_sleep."""
    intro = intro_res or {}
    gmm_res = (intro.get("gmm_regime_thresholds") or {})
    c_res = causal_res or {}
    sleep_extra["gmm_k_selected"] = int(gmm_res.get("best_k", 0) or 0)
    sleep_extra["gmm_thresh_low"] = float(gmm_res.get("low_threshold", 0.0) or 0.0)
    sleep_extra["gmm_thresh_high"] = float(gmm_res.get("high_threshold", 0.0) or 0.0)
    sleep_extra["mala_temp_scale"] = float(intro.get("mala_temp_scale", sleep_extra.get("mala_temp_scale", 1.0)) or 1.0)
    sleep_extra["mcd_outlier_frac"] = float(intro.get("mcd_outlier_frac", sleep_extra.get("mcd_outlier_frac", 0.0)) or 0.0)
    sleep_extra["replay_top_k"] = int(intro.get("replay_top_k", sleep_extra.get("replay_top_k", 0)) or 0)
    sleep_extra["latent_confounders_cnt"] = int((c_res.get("notears_diag") or {}).get("confounders_detected", 0) or 0)
    sleep_extra["records_analyzed"] = int(getattr(stats, "records_analyzed", 0) or 0)
    sleep_extra["records_consolidated"] = int(getattr(stats, "consolidated_records", 0) or 0)
    sleep_extra["records_pruned"] = int(getattr(stats, "pruned_stale_facts", 0) or 0)
    # stats to typu ConsolidationStats (spec/models.py): `mdl_schemas_baked` jest
    # polem natywnym — ukryty alias-fallback `compacted_episodes` usunięty.
    sleep_extra["mdl_schemas_baked"] = int(stats.mdl_schemas_baked or 0)
    sleep_extra["mdl_bits_saved"] = float(getattr(stats, "mdl_bits_saved", 0.0) or 0.0)
    sleep_extra["mdl_episodes_compressed"] = int(getattr(stats, "mdl_episodes_compressed", 0) or 0)
    return sleep_extra


def run_mnemosyne_r5_consolidation(
    db_path: Path | None = None,
    *,
    max_batch: int = 128,
    budget_ms: float = 250.0,
) -> dict[str, str | int | float]:
    """R5: Bounded, idempotent SQLite episodic consolidation of Mnemosyne working_memory during sleep (0 MCP)."""
    t0 = time.perf_counter()
    target = Path(db_path) if db_path is not None else resolve_default_mnemosyne_db_path()
    if not target.is_file():
        return {"status": "absent", "consolidated": 0, "elapsed_ms": 0.0}
    conn: sqlite3.Connection | None = None
    consolidated_n = 0
    try:
        conn = sqlite3.connect(str(target), timeout=max(0.05, float(budget_ms) / 1000.0))
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        tables = {
            str(r[0])
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        if "working_memory" not in tables or "episodic_memory" not in tables:
            return {"status": "schema_absent", "consolidated": 0, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
        cols_wm = {str(r[1]) for r in cur.execute("PRAGMA table_info(working_memory)").fetchall()}
        if "consolidated" in cols_wm:
            where_uncons = "WHERE COALESCE(consolidated, 0) = 0"
        elif "consolidated_at" in cols_wm:
            where_uncons = "WHERE consolidated_at IS NULL OR TRIM(CAST(consolidated_at AS TEXT)) = ''"
        else:
            where_uncons = ""
        sess_expr = "COALESCE(session_id, 'default')" if "session_id" in cols_wm else "'default'"
        rows = cur.execute(
            f"SELECT id, {sess_expr} AS session_id, content FROM working_memory {where_uncons} ORDER BY id ASC LIMIT ?",
            (max(1, int(max_batch)),),
        ).fetchall()
        if not rows:
            return {"status": "noop_clean", "consolidated": 0, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
        cols_cl: set[str] = set()
        if "consolidation_log" in tables:
            cols_cl = {str(r[1]) for r in cur.execute("PRAGMA table_info(consolidation_log)").fetchall()}
            if "wm_id" in cols_cl:
                logged = {
                    str(r[0])
                    for r in cur.execute("SELECT wm_id FROM consolidation_log WHERE wm_id IS NOT NULL").fetchall()
                }
                rows = [r for r in rows if str(r["id"]) not in logged]
        if not rows:
            return {"status": "noop_clean", "consolidated": 0, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3)}
        now_ts = time.time()
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ts))
        by_sess: dict[str, list[sqlite3.Row]] = {}
        for r in rows:
            by_sess.setdefault(str(r["session_id"] or "default"), []).append(r)
        cols_ep = {str(r[1]) for r in cur.execute("PRAGMA table_info(episodic_memory)").fetchall()}
        with conn:
            for sid, grp in by_sess.items():
                if (time.perf_counter() - t0) * 1000.0 >= float(budget_ms):
                    break
                summary = " | ".join(str(r["content"] or "").strip()[:160] for r in grp[:8] if str(r["content"] or "").strip())[:1000]
                text_body = summary or f"session {sid} episode"
                wm_ids = [r["id"] for r in grp]
                wm_ids_str = [str(wid) for wid in wm_ids]
                if {"summary", "session_id", "source_wm_count", "created_at"} <= cols_ep:
                    cur.execute(
                        "INSERT INTO episodic_memory (summary, session_id, source_wm_count, created_at) VALUES (?, ?, ?, ?)",
                        (text_body, sid, len(grp), now_ts),
                    )
                elif {"summary", "session_id"} <= cols_ep:
                    cur.execute(
                        "INSERT INTO episodic_memory (summary, session_id) VALUES (?, ?)",
                        (text_body, sid),
                    )
                elif {"id", "content", "session_id"} <= cols_ep:
                    ep_key = f"ep_r5_{sid[:24]}_{wm_ids_str[0][:16]}_{wm_ids_str[-1][:16]}"
                    cand_vals: dict[str, Any] = {
                        "id": ep_key, "content": text_body, "source": "atlas_sleep_r5",
                        "timestamp": now_ts, "session_id": sid, "importance": 0.65,
                        "metadata_json": f'{{"source_wm_count":{len(wm_ids)}}}',
                        "summary_of": f"wm:{wm_ids_str[0][:16]}..{wm_ids_str[-1][:16]}",
                        "created_at": now_ts,
                    }
                    use_cols = [c for c in cand_vals if c in cols_ep]
                    col_sql, q_sql = ", ".join(use_cols), ", ".join("?" for _ in use_cols)
                    cur.execute(
                        f"INSERT OR IGNORE INTO episodic_memory ({col_sql}) VALUES ({q_sql})",
                        [cand_vals[c] for c in use_cols],
                    )
                else:
                    continue
                ep_id = int(cur.lastrowid or 0)
                if "consolidation_log" in tables:
                    if {"wm_id", "episodic_id", "consolidated_at"} <= cols_cl:
                        cur.executemany(
                            "INSERT OR IGNORE INTO consolidation_log (wm_id, episodic_id, consolidated_at) VALUES (?, ?, ?)",
                            [(wid, ep_id, now_ts) for wid in wm_ids],
                        )
                    elif {"session_id", "items_consolidated", "summary_preview", "created_at"} <= cols_cl:
                        cur.execute(
                            "INSERT INTO consolidation_log (session_id, items_consolidated, summary_preview, created_at) VALUES (?, ?, ?, ?)",
                            (sid, len(wm_ids), text_body[:240], now_iso),
                        )
                if "consolidated" in cols_wm:
                    placeholders = ",".join("?" for _ in wm_ids)
                    cur.execute(f"UPDATE working_memory SET consolidated = 1 WHERE id IN ({placeholders})", wm_ids)
                elif "consolidated_at" in cols_wm:
                    placeholders = ",".join("?" for _ in wm_ids)
                    cur.execute(
                        f"UPDATE working_memory SET consolidated_at = ? WHERE id IN ({placeholders})",
                        [now_iso, *wm_ids],
                    )
                consolidated_n += len(wm_ids)
        return {
            "status": "consolidated" if consolidated_n > 0 else "noop_clean",
            "consolidated": consolidated_n,
            "elapsed_ms": round(max(0.01, (time.perf_counter() - t0) * 1000.0), 3),
        }
    except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
        log_event("l3_procedural", "WARNING", "Mnemosyne R5 sleep consolidation skipped: %s", exc)
        return {
            "status": "error",
            "consolidated": consolidated_n,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    finally:
        if conn is not None:
            conn.close()

