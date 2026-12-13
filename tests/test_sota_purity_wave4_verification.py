"""Wave 4 verification gate: anti-gaming AST checks & Lakehouse FixedShapeTensor null safety (RED -> GREEN)."""
from __future__ import annotations

import importlib.util
import pathlib
import re
from typing import Any

import numpy as np
import pyarrow as pa

from atlas_memory.substrate.lakehouse import CognitiveLakehouse

_REPO = pathlib.Path(__file__).resolve().parents[1]
_SRC = _REPO / "src" / "atlas_memory"
_SCRIPT = _REPO / "scripts" / "ast_purity.py"
_MAPPING_RE = re.compile(r"isinstance\([^,]+,\s*(?:collections\.abc\.)?(?:Mapping|MutableMapping)\)")


def _load_ast_purity() -> Any:
    spec = importlib.util.spec_from_file_location("ast_purity_w4_verify", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ast_purity_blocks_mapping_and_type_dict_gaming() -> None:
    """AST scanner must reject Mapping/MutableMapping and `type(x) is dict` gaming, and repo Mapping count <= 35."""
    mod = _load_ast_purity()
    gaming_snippets = [
        ("mapping_check", "def f(x):\n    return isinstance(x, Mapping)\n"),
        ("mutable_mapping_check", "def f(x):\n    return isinstance(x, MutableMapping)\n"),
        ("abc_mapping_check", "def f(x):\n    return isinstance(x, collections.abc.Mapping)\n"),
        ("type_is_dict", "def f(x):\n    return type(x) is dict\n"),
        ("type_eq_dict", "def f(x):\n    return type(x) == dict\n"),
    ]
    for label, snippet in gaming_snippets:
        hits = [h for h in mod.analyze_sota2028_source(snippet, "cognition/probe.py") if h["rule"] == "dict_shotgun_parse"]
        assert hits, f"Gaming snippet {label!r} bypassed dict_shotgun_parse!"

    mapping_hits = 0
    for p in _SRC.rglob("*.py"):
        mapping_hits += len(_MAPPING_RE.findall(p.read_text(encoding="utf-8")))
    assert mapping_hits <= 35, f"Mapping/MutableMapping gaming detected: {mapping_hits} > 35 across src/atlas_memory/"


def test_lakehouse_notears_fst_null_row_and_empty_table(tmp_path: pathlib.Path) -> None:
    """Lakehouse build_notears_trajectory_matrix handles FixedShapeTensor with null rows (0 NaNs) and empty tables."""
    lh = CognitiveLakehouse(base_dir=tmp_path)
    fst_type = pa.fixed_shape_tensor(pa.float32(), [4])

    # 1. Non-empty FixedShapeTensorArray with a null row in the middle
    fst_with_null = pa.FixedShapeTensorArray.from_storage(
        fst_type,
        pa.array([[1.0, 0.2, 0.3, 0.4], None, [0.5, 1.2, 0.1, 0.9]], type=pa.list_(pa.float32(), 4)),
    )
    tbl = pa.table({
        "session_id": pa.array(["s1", "s1", "s1"], type=pa.string()),
        "timestamp": pa.array([1.0, 2.0, 3.0], type=pa.float64()),
        "step_id": pa.array([1, 2, 3], type=pa.int64()),
        "entity": pa.array(["svc:alpha", "svc:beta", "svc:gamma"], type=pa.string()),
        "latent_vector": fst_with_null,
    })
    mat, names = lh.build_notears_trajectory_matrix(trajectory_table=tbl, min_support=1)
    assert mat.dtype == np.float64
    assert mat.shape[0] == 2, f"Expected 2 finite non-null rows, got shape {mat.shape}"
    assert np.all(np.isfinite(mat)), f"NaN/Inf leaked from null FixedShapeTensor row: {mat}"
    assert len(names) == mat.shape[1]

    # 2. Empty 0-row FixedShapeTensorArray
    fst_empty = pa.FixedShapeTensorArray.from_storage(
        fst_type,
        pa.array([], type=pa.list_(pa.float32(), 4)),
    )
    tbl_empty = pa.table({
        "session_id": pa.array([], type=pa.string()),
        "timestamp": pa.array([], type=pa.float64()),
        "step_id": pa.array([], type=pa.int64()),
        "entity": pa.array([], type=pa.string()),
        "latent_vector": fst_empty,
    })
    mat0, names0 = lh.build_notears_trajectory_matrix(trajectory_table=tbl_empty, min_support=1)
    assert mat0.shape == (0, 0) and names0 == []
