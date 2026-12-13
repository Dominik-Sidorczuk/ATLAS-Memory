"""SOTA 2028 Wave 1 gate (W1-T1..W1-T3): spec/substrate type surface + columnar purity + per-ring AST enforcement.

Zero mocks, zero PII, in-process only (no daemon spawn) so the file fits the fast-suite budget.
"""
from __future__ import annotations

import ast
import asyncio
import re
import sys
from pathlib import Path

import numpy as np

import atlas_memory.spec.models as models_mod
from atlas_memory.substrate.hot_buffer import HotBufferPolicy
from atlas_memory.substrate.vector_index import USearchVectorStore

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src" / "atlas_memory"

_VECTOR_HIT_FIELDS = {
    "key",
    "kv_key",
    "upsert_key",
    "text",
    "score",
    "confidence",
    "timestamp",
    "session_id",
    "epistemic_status",
    "is_superseded",
    "source_type",
    "metadata",
    "vector",
    "via_dense",
    "via_sparse",
    "sparse_score",
}

_SUBSTRATE_NO_TO_PYDICT = (
    "graph_store_orphan_gc.py",
    "checkpoints.py",
    "lakehouse.py",
    "kv_wal.py",
    "state_repo.py",
    "write_path.py",
    "write_tx.py",
)


def _attribute_calls(src: str, names: frozenset[str]) -> list[str]:
    """Return 'lineno:attr' for every Attribute-call node named in `names` (AST, docstring-safe)."""
    tree = ast.parse(src)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in names:
            hits.append(f"{node.lineno}:{node.func.attr}")
    return hits


def _isinstance_dict_hits(src: str) -> list[int]:
    """Line numbers of isinstance(..., dict) checks that are NOT a parse-at-boundary boundary."""
    lines: list[int] = []
    for i, line in enumerate(src.splitlines(), start=1):
        if re.search(r"isinstance\([^)]{0,80},\s*(dict|Mapping)\s*\)", line):
            lines.append(i)
    return lines


def test_w1_t1_vector_hit_and_hot_buffer_typed_boundary(tmp_path: Path) -> None:
    """W1-T1: search()/_execute_vector_search() return only VectorHit; get_active() only HotBufferEntry."""
    import msgspec

    vec_hit_cls = getattr(models_mod, "VectorHit", None)
    assert vec_hit_cls is not None, "spec/models.py has no VectorHit"
    assert issubclass(vec_hit_cls, msgspec.Struct), "VectorHit is not a msgspec.Struct"
    assert _VECTOR_HIT_FIELDS.issubset(set(vec_hit_cls.__struct_fields__)), (
        "VectorHit missing directive fields: " f"{sorted(_VECTOR_HIT_FIELDS - set(vec_hit_cls.__struct_fields__))}"
    )

    graph_hit_cls = getattr(models_mod, "GraphHit", None)
    assert graph_hit_cls is not None and issubclass(graph_hit_cls, msgspec.Struct)

    store = USearchVectorStore(location=str(tmp_path / "vec"), dimension=16)
    q = np.ones(16, dtype=np.float32)
    q /= np.linalg.norm(q)
    store.upsert_sync(
        "fact:w1:k1",
        q,
        payload={"upsert_key": "fact:w1:k1", "kv_key": "fact:w1:k1", "text": "Wave one typed hit"},
    )
    sync_hits = store._execute_vector_search(
        q, top_k=5, min_similarity=0.1, session_id=None, with_vectors=True
    )
    assert sync_hits, "typed search returned no hits for a seeded vector"
    assert all(isinstance(h, vec_hit_cls) for h in sync_hits), (
        f"_execute_vector_search leaked non-VectorHit types: {[type(h).__name__ for h in sync_hits]}"
    )
    async_hits = asyncio.run(
        store.search(
            "Wave one typed hit", top_k=5, min_similarity=0.1, query_vector=q, with_vectors=True
        )
    )
    assert async_hits, "search() returned no hits for a seeded vector"
    assert all(isinstance(h, vec_hit_cls) for h in async_hits), (
        f"search() leaked non-VectorHit types: {[type(h).__name__ for h in async_hits]}"
    )

    hb = HotBufferPolicy(maxlen=16, ttl_seconds=600)
    hb.update("fact:w1:hb", "Wave one hot buffer entry", confidence=0.95)
    active = hb.get_active()
    assert active, "get_active() returned nothing after update()"
    entry_cls = models_mod.HotBufferEntry
    assert all(isinstance(e, entry_cls) for e in active), (
        f"get_active() leaked non-HotBufferEntry types: {[type(e).__name__ for e in active]}"
    )


def test_w1_t2_kv_state_row_and_zero_to_pydict_in_substrate() -> None:
    """W1-T2: KVStateRow msgspec struct exists with a serialization-boundary to_dict(); no to_pydict/to_pylist in Ring 2."""
    import msgspec

    row_cls = getattr(models_mod, "KVStateRow", None)
    assert row_cls is not None, "spec/models.py has no KVStateRow"
    assert issubclass(row_cls, msgspec.Struct), "KVStateRow is not a msgspec.Struct"
    fields = set(row_cls.__struct_fields__)
    assert {"key", "value"}.issubset(fields), f"KVStateRow lacks key/value (fields={sorted(fields)})"
    to_dict = getattr(row_cls, "to_dict", None)
    assert callable(to_dict), "KVStateRow has no to_dict() serialization boundary"
    built = row_cls(key="fact:w1:row", value="wave one payload").to_dict()
    assert built["key"] == "fact:w1:row" and built["value"] == "wave one payload"

    gs = (_SRC_ROOT / "substrate" / "graph_store_store.py").read_text(encoding="utf-8")
    assert not _isinstance_dict_hits(gs), (
        f"graph_store_store.py still shotgun-parses domain metadata at lines {_isinstance_dict_hits(gs)}"
    )

    banned = frozenset({"to_pydict", "to_pylist"})
    offenders: list[str] = []
    for name in _SUBSTRATE_NO_TO_PYDICT:
        path = _SRC_ROOT / "substrate" / name
        assert path.exists(), f"expected substrate module missing: {path}"
        hits = _attribute_calls(path.read_text(encoding="utf-8"), banned)
        if hits:
            offenders.append(f"{name}:{hits}")
    assert not offenders, f"to_pydict/to_pylist still in Ring 2: {offenders}"


def test_w1_t3_ast_purity_per_ring_enforcement_and_negative_control() -> None:
    """W1-T3: ast_purity enforces spec/ + substrate/ as HARD FAIL and rejects synthetic dict-glue/to_pydict."""
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    import ast_purity

    gates = ast_purity.run_all_ast_purity_gates(_SRC_ROOT)
    failed = {rule: viols for rule, viols in gates.items() if viols}
    assert not failed, f"ast_purity HARD FAIL: {failed}"

    scanner = getattr(ast_purity, "analyze_sota2028_source", None)
    assert callable(scanner), "analyze_sota2028_source missing in scripts/ast_purity.py"

    bad_snippets = (
        ("dict_getattr", "substrate/state_repo.py", "def f(h):\n    return dict(getattr(h, 'metadata', {}) or {})\n"),
        ("to_pydict", "substrate/checkpoints.py", "def g(tbl):\n    return tbl.to_pydict()\n"),
        ("to_pylist", "substrate/kv_wal.py", "def h(tbl):\n    return tbl.to_pylist()\n"),
    )
    for label, rel_path, snippet in bad_snippets:
        assert scanner(snippet, rel_path), f"negative control {label!r} bypassed the SOTA analyzer"

    good_snippet = "def ok(tbl):\n    return tbl.column('x').to_numpy(zero_copy_only=False)\n"
    assert not scanner(good_snippet, "substrate/checkpoints.py"), "columnar to_numpy wrongly reported as a violation"

    enforcement = getattr(ast_purity, "RING_ENFORCEMENT", None)
    assert isinstance(enforcement, dict), "ast_purity.RING_ENFORCEMENT registry missing"
    assert enforcement.get("spec") is True and enforcement.get("substrate") is True, (
        f"spec/substrate must be HARD FAIL in Wave 1, got {enforcement!r}"
    )
    # Wave 2 promoted cognition+math to HARD; Wave 1 rings must stay HARD regardless.
    assert enforcement.get("spec") is True and enforcement.get("substrate") is True
    for ring in ("cognition", "math", "telemetry", "runtime"):
        assert isinstance(enforcement.get(ring), bool), f"{ring} enforcement flag missing: {enforcement!r}"
