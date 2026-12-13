"""Wave 2 (SOTA 2028) purity gate: zero-glue SoA cognition + native math interfaces.

0 mocks, 0 PII. Controller-owned; RED proven on pristine base commit before src edits.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
COGN = SRC / "atlas_memory" / "cognition"
MATH = SRC / "atlas_memory" / "math"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

# Baselines captured on pristine 13034ad (Wave 1 HEAD) — proof-of-work anchors.
BASELINE_CANDIDATES_ISINST_DICT = 59
BASELINE_READPIPE_ISINST_DICT = 14
BASELINE_READPIPE_MATERIALIZE = 5

_BANNED_HELPERS = ("_item_get", "_extract_hit_dict", "_extract_hit_obj", "_extract_hit")


def _src(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _ring_of(rel: str) -> str:
    return rel.split("/", 1)[0]


def _analyzer_hits(rel_paths: list[str]) -> list[str]:
    import ast_purity

    assert not hasattr(ast_purity, "SOTA2028_RESIDUAL_LEDGER"), "residual ledger must stay deleted"
    hits: list[str] = []
    for rel in rel_paths:
        for v in ast_purity.analyze_sota2028_source(_src(SRC / "atlas_memory" / rel), rel):
            hits.append(f"{rel}:{v['lineno']}:{v['rule']}")
    return hits


def _count(pattern: str, text: str) -> int:
    return len(re.findall(pattern, text))


def test_w2_t1_candidates_and_read_pipeline_zero_dict_glue() -> None:
    """W2-T1: retrieval pipeline operates on typed SoA columns, no dict/attr shotgun."""
    cand_src = _src(COGN / "candidates.py")
    rp_src = _src(COGN / "read_pipeline.py")

    for label, text in (("candidates.py", cand_src), ("read_pipeline.py", rp_src)):
        tree = ast.parse(text)
        called = {
            n.func.id
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        banned = _BANNED_HELPERS[:3] if "_extract_hit" not in text else _BANNED_HELPERS
        overlap = sorted(name for name in banned if name in called or re.search(rf"\b{name}\b", text))
        assert not overlap, f"{label} still references dict-extraction helpers: {overlap}"
        assert "CandidateSoABatch" in text, f"{label} must operate on CandidateSoABatch columns"

    assert _count(r"dict\(\s*getattr\(", cand_src) == 0, "candidates.py has dict(getattr(...)) glue"
    assert _count(r"dict\(\s*getattr\(", rp_src) == 0, "read_pipeline.py has dict(getattr(...)) glue"
    assert _count(r"isinstance\([^)]{0,80},\s*dict\s*\)", rp_src) < BASELINE_READPIPE_MATERIALIZE or _count(
        r"materialize_dict\(", rp_src
    ) < BASELINE_READPIPE_MATERIALIZE, (
        f"read_pipeline.py materialize_dict calls not reduced (< {BASELINE_READPIPE_MATERIALIZE})"
    )
    n_c = _count(r"isinstance\([^)]{0,80},\s*dict\s*\)", cand_src)
    n_r = _count(r"isinstance\([^)]{0,80},\s*dict\s*\)", rp_src)
    assert n_c < BASELINE_CANDIDATES_ISINST_DICT, (
        f"candidates.py isinstance-dict shotgun not cut: {n_c} >= baseline {BASELINE_CANDIDATES_ISINST_DICT}"
    )
    assert n_r < BASELINE_READPIPE_ISINST_DICT, (
        f"read_pipeline.py isinstance-dict shotgun not cut: {n_r} >= baseline {BASELINE_READPIPE_ISINST_DICT}"
    )


def test_w2_t2_math_interfaces_typed_and_vectorized_parity() -> None:
    """W2-T2: junk_mask_soa on typed CandidateSoABatch matches per-record is_junk_record."""
    from atlas_memory.math.optimization import is_junk_record, junk_mask_soa
    from atlas_memory.spec.models import CandidateSoABatch

    batch = CandidateSoABatch(
        keys=["fact:real:alpha", "probe:x", "fact:beta:gamma", "bench:delta"],
        vectors=np.zeros((4, 4), dtype=np.float32),
        raw_dense=np.zeros(4, dtype=np.float32),
        raw_bm25=np.zeros(4, dtype=np.float32),
        raw_ppr=np.zeros(4, dtype=np.float32),
        confidences=np.ones(4, dtype=np.float32),
        timestamps=np.zeros(4, dtype=np.float64),
        cpof_severities=np.zeros(4, dtype=np.float32),
        token_counts=np.zeros(4, dtype=np.int32),
        channel_mask=np.ones((4, 4), dtype=np.bool_),
        subjects=["alpha real subject", "test:scratch", "gamma object long enough", "short"],
        predicates=["has", "has", "has", "has"],
        objects=[
            "a perfectly long object value",
            "tiny",
            "another sufficiently long value here",
            "x",
        ],
        source_types=["observation", "test", "probe", "bench"],
    )
    mask = junk_mask_soa(batch)
    assert isinstance(mask, np.ndarray) and mask.dtype == np.bool_ and mask.shape == (4,), (
        f"junk_mask_soa must return bool ndarray shape (N,), got {type(mask)} {getattr(mask, 'dtype', None)} "
        f"{getattr(mask, 'shape', None)}"
    )
    expected = np.array(
        [
            is_junk_record(
                {
                    "subject": batch.subjects[i],
                    "key": batch.keys[i],
                    "source_type": batch.source_types[i],
                    "value": batch.objects[i],
                }
            )
            for i in range(4)
        ],
        dtype=np.bool_,
    )
    assert np.array_equal(mask, expected), f"junk_mask_soa parity broken: {mask.tolist()} != {expected.tolist()}"

    opt_src = _src(MATH / "optimization.py")
    mcts_src = _src(MATH / "mcts.py")
    assert "CandidateSoABatch" in opt_src, "junk_mask_soa must be typed on CandidateSoABatch"
    assert _count(r"dict\(\s*getattr\(", opt_src) == 0, "optimization.py has dict(getattr(...)) glue"
    assert _count(r"dict\(\s*getattr\(", mcts_src) == 0, "mcts.py has dict(getattr(...)) glue"
    assert not re.search(r"\b_extract_hit\b", mcts_src), "mcts.py still uses dict hit extraction bridge"

    hits = _analyzer_hits(["math/optimization.py", "math/mcts.py", "cognition/arbiter.py", "cognition/render.py"])
    assert not hits, "domain getattr glue remains in Wave-2 math/cognition files: " + ", ".join(hits)


def test_w2_t3_ast_purity_hard_rings_cognition_math() -> None:
    """W2-T3: ast_purity enforces HARD FAIL on cognition/math (spec/substrate from Wave 1).

    Wave-3 contract update (1 FALA = 1 COMMIT doctrine): telemetry/runtime were report-only
    residual at Wave-2 close (`ece3ab2`); Wave 3 promoted the whole src/ tree to HARD FAIL,
    so this gate now asserts that registry state instead of the old staged rollout.
    """
    import ast_purity

    enforcement = getattr(ast_purity, "RING_ENFORCEMENT", None)
    assert isinstance(enforcement, dict), "RING_ENFORCEMENT mapping missing in scripts/ast_purity.py"
    for ring in ("spec", "substrate", "cognition", "math", "telemetry", "runtime"):
        assert enforcement.get(ring) is True, f"ring {ring!r} must be HARD FAIL, got {enforcement.get(ring)!r}"

    proc = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "ast_purity.py")],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"ast_purity must pass on Wave-2 tree, exit={proc.returncode}:\n{out[-2000:]}"
    assert not re.search(r"sota2028-residual.*ring=(cognition|math)", out), (
        f"cognition/math must report zero residuals:\n{out}"
    )
    enforcement_line = next((ln for ln in out.splitlines() if "enforcement:" in ln), "")
    assert "cognition=hard" in enforcement_line and "math=hard" in enforcement_line, (
        f"CLI must announce cognition/math hard enforcement, got: {enforcement_line!r}"
    )

    scanner = getattr(ast_purity, "analyze_sota2028_source", None)
    assert callable(scanner), "analyze_sota2028_source missing in scripts/ast_purity.py"

    bad_snippets = (
        (
            "cognition_nested_getattr",
            "cognition/render.py",
            "def f(r):\n    return getattr(r, 'subject', getattr(r, 'key', ''))\n",
        ),
        (
            "cognition_dict_getattr",
            "cognition/arbiter.py",
            "def f(item):\n    return dict(getattr(item, 'metadata', {}) or {})\n",
        ),
        (
            "math_to_pydict",
            "math/optimization.py",
            "def g(tbl):\n    return tbl.to_pydict()\n",
        ),
        (
            "math_getattr_cascade",
            "math/ttt.py",
            "def h(cp):\n    return getattr(cp, 'lifetime_energy', getattr(cp, 'total_energy', 0.0))\n",
        ),
    )
    for label, rel, snippet in bad_snippets:
        assert scanner(snippet, rel), f"negative control {label!r} bypassed the SOTA analyzer"

    good = "def ok(batch):\n    return np.asarray(batch.objects, dtype=object)\n"
    assert not scanner(good, "cognition/candidates.py"), "typed ndarray access wrongly flagged"
    assert _analyzer_hits(
        [
            "cognition/candidates.py",
            "cognition/read_pipeline.py",
            "cognition/sleep_pipeline.py",
            "cognition/sop_baker.py",
        ]
    ) == [], "Wave-2 cognition files still contain analyzer-flagged glue"
