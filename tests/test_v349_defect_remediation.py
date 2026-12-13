"""V349 RED: contracts for the 10 defects observed in live akwarium sessions.

Each test fails on the pre-remediation code and must pass after the fix:

P0-1  measurement series must not collide on one SMT variable (dated keys).
P0-2  subject-less Mnemosyne supplements must not share a bucket key.
P1-2  what_if must flag a null model instead of reporting ate_shift=0.0.
P2-2  OED evaluation on a missing node must report "not measured", not 0.0.
P3-2  EpistemicWritePath.suspend must hide the record from the vector channel.
P3-3  repeated task feedback without new evidence must not inflate confidence.

Zero unittest.mock: real VerifiedKVStore / USearchVectorStore instances, plain
dict stubs only at external boundaries (a provider object the bridge calls into).
"""
from __future__ import annotations

import asyncio

import pytest

from atlas_memory.math.causal_bn import (
    compile_causal_bayes_net,
    evaluate_oed_observation,
    interventional_query_do,
)
from atlas_memory.math.symbolic import check_consistency_smt, extract_smt_constraints_nl
from atlas_memory.runtime.hermes_bridge import supplement_prefetch_from_mnemosyne
from atlas_memory.spec.bus import CausalEdge, RecallHit
from atlas_memory.substrate.kv_wal import VerifiedKVStore
from atlas_memory.substrate.vector_index import USearchVectorStore
from atlas_memory.substrate.write_path import EpistemicWritePath

# --------------------------------------------------------------------------- P0-1


def _constraint_vars(key: str, val: str, meta: dict) -> set[str]:
    out = extract_smt_constraints_nl(key, val, meta)
    return {v for c in out for v in c.get("vars", ())}


def test_p0_1_dated_measurements_do_not_share_an_smt_variable():
    """Two dated NO2 readings are separate observations, not one re-asserted variable."""
    meta = {"smt_var": "qty:conc_ppm"}
    v8 = _constraint_vars("akwarium:obserwacja:2026-12-08:no2", "== 20", meta)
    v11 = _constraint_vars("akwarium:obserwacja:2026-12-11:no2", "== 30", meta)
    assert v8 and v11
    assert not (v8 & v11), f"measurement series collapsed onto shared SMT var(s): {v8 & v11}"


def test_p0_1_measurement_series_is_smt_consistent():
    """A newer reading of the same parameter must not be an UNSAT conflict."""
    from atlas_memory.spec.bus import SmtClaim

    meta = (("smt_var", "qty:conc_ppm"),)
    existing = (SmtClaim(key="akwarium:obserwacja:2026-12-08:no2", var_scope="test", kind="observation", raw_value="== 20", metadata=meta),)
    verdict = check_consistency_smt(
        existing,
        incoming=SmtClaim(key="akwarium:obserwacja:2026-12-11:no2", var_scope="test", kind="observation", raw_value="== 30", metadata=meta),
    )
    assert verdict.satisfiable, f"normal tank dynamics rejected: {verdict.status} {verdict.details}"


def test_p0_1_control_genuine_contradiction_still_unsat():
    """Guard: undated (non-measurement) bounds that truly contradict stay UNSAT."""
    from atlas_memory.spec.bus import SmtClaim

    existing = (SmtClaim(key="lesson:budget_limit", var_scope="test", kind="constraint", raw_value="at most 100"),)
    verdict = check_consistency_smt(
        existing,
        incoming=SmtClaim(key="lesson:budget_min", var_scope="test", kind="constraint", raw_value="at least 250"),
    )
    assert not verdict.satisfiable, "real contradiction (100 <= x, x >= 250) was not detected"


# --------------------------------------------------------------------------- P0-2


def test_p0_2_subject_less_supplements_do_not_share_a_bucket_key():
    class _Mnemo:
        def recall_records(self, query, session_id=None, top_k=4):  # noqa: ANN001, ARG002
            return (
                RecallHit(key="", value="W akwarium pojawiły się okrzemki na szybie, światło było zbyt słabe i glony zielone urosły"),
                RecallHit(key="", value="Światło w akwarium świeci dwanaście godzin, okrzemki zniknęły po podmianie wody"),
            )

    class _Provider:
        _mnemosyne = _Mnemo()
        _worker = None

        def _ensure_mnemosyne_initialized(self, session_id=None):  # noqa: ANN001, ARG002
            return None

    captured: list[dict] = []

    def _render(records, max_object_chars=1200):  # noqa: ANN001, ARG002
        captured.extend(r for r in records if isinstance(r, dict))
        return "rendered"

    supplement_prefetch_from_mnemosyne(
        _Provider(),
        query="okrzemki światło akwarium glony",
        session_id="sess_v349",
        uds_res={"reason": "atlas_low_relevance", "records": []},
        render_fn=_render,
    )

    keys = [str(r.get("key") or r.get("subject") or "") for r in captured]
    assert keys, "bridge returned no supplement records for a domain query"
    assert all(k != "mnemosyne:fact:supplement" for k in keys), f"shared bucket key resurrected: {keys}"
    assert len(set(keys)) == len(keys), f"distinct records share one key: {keys}"


# --------------------------------------------------------------------------- P1-2


def test_p1_2_missing_target_is_a_null_model_not_zero_effect():
    bn = compile_causal_bayes_net([CausalEdge(source="akwarium", target="glony", weight=0.8)])
    res = interventional_query_do(bn, {"akwarium": 1}, "nieistniejacy_wezel")
    assert res.status == "target_not_found", res
    assert res.p_do is None, res
    assert res.do_calculus_ate is None, f"fabricated measurement: ate={res.do_calculus_ate!r}"


def test_p1_2_unresolved_intervention_is_flagged():
    bn = compile_causal_bayes_net([CausalEdge(source="akwarium", target="glony", weight=0.8)])
    res = interventional_query_do(bn, {"koszyk_zakupowy": 1}, "glony")
    assert res.status == "intervention_not_found", f"no do-node resolved yet do reported applied: {res}"
    assert res.p_do is None and res.do_calculus_ate is None, res


# --------------------------------------------------------------------------- P2-2


def test_p2_2_oed_missing_node_reports_not_measured():
    bn = compile_causal_bayes_net([CausalEdge(source="probe_a", target="target_a", weight=0.9)])
    res = evaluate_oed_observation(bn, "target_a", "brak_takiego_wezla", 1)
    assert res.status == "node_not_found"
    assert res.entropy_reduction_nats is None, f"0.0 fabricated for a missing node: {res}"
    assert res.entropy_reduction_ratio is None, res


# --------------------------------------------------------------------------- P3-2


def test_p3_2_suspend_hides_record_from_vector_channel(tmp_path):
    kv = VerifiedKVStore(db_path=str(tmp_path / "kv.db"))
    vec = USearchVectorStore(location=str(tmp_path / "vec.db"), dimension=8)
    wp = EpistemicWritePath(kv_store=kv, vector_store=vec)
    key = "akwarium:obserwacja:2026-12-11:no2"
    res = wp.write(key, "30 ppm dwutlenku azotu po podmianie wody", 0.9, {"source": "pomiar"})
    assert res.persisted, res

    def _hits():
        return asyncio.run(
            vec.search(
                "dwutlenek azotu po podmianie wody",
                top_k=5,
                min_similarity=0.0,
            )
        )

    before = [h.key for h in _hits()]
    assert key in before, f"sanity: record not searchable before suspend: {before}"

    wp.suspend(key)
    after = [h.key for h in _hits()]
    assert key not in after, f"suspended record still returned by the vector channel: {after}"


# --------------------------------------------------------------------------- P3-3


def test_p3_3_repeated_feedback_without_new_evidence_does_not_inflate(tmp_path):
    kv = VerifiedKVStore(db_path=str(tmp_path / "kv2.db"))
    wp = EpistemicWritePath(kv_store=kv)
    key = "fact:akwarium:ferox:dawka_ml"
    wp.write(key, "10 ml", 0.60, {"source_type": "user_explicit"})
    seen = []
    for _ in range(4):
        wp.write(key, None, 0.60, {"task_feedback": "success"})
        state = kv.get_sync(key) or {}
        seen.append(float(state.get("confidence", -1.0)))
    assert seen[0] == pytest.approx(0.65, abs=1e-9), f"first corroboration must be one +0.05: {seen}"
    assert seen[-1] == pytest.approx(0.65, abs=1e-9), f"confidence inflated without new evidence: {seen}"


def test_p3_3_confidence_evidence_signature_is_recorded(tmp_path):
    kv = VerifiedKVStore(db_path=str(tmp_path / "kv3.db"))
    wp = EpistemicWritePath(kv_store=kv)
    key = "fact:akwarium:d50:dawka_ml"
    wp.write(key, "5 ml", 0.5, {})
    wp.write(key, None, 0.5, {"task_feedback": "success"})
    rec = kv.get_sync(key) or {}
    meta = rec.get("metadata") or {}
    sig = meta.get("feedback_signature") or {}
    assert isinstance(sig, (dict, list, str)) and sig, f"no evidence signature stored: {meta.keys()}"
