"""SOTA 2028 Type & Columnar Purity RED/GREEN gate (SP-T1..SP-T4): parse-at-boundary, zero dict-glue, zero opt_attr."""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from conftest import atlas_test_models_dir

import atlas_memory.cognition.candidates as cand_mod
import atlas_memory.math.optimization as opt_mod
import atlas_memory.runtime.rpc as rpc_mod
import atlas_memory.spec.models as models_mod
from atlas_memory.spec.models import CandidateSoABatch
from atlas_memory.substrate.hot_buffer import HotBufferPolicy
from atlas_memory.substrate.vector_index import USearchVectorStore

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CACHE_SRC = Path("/tmp/atlas_m1_cache")


def _rpc(sock_path: Path, method: str, params: dict[str, Any] | None = None, timeout: float = 45.0) -> dict[str, Any]:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode("utf-8")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(sock_path))
        sock.sendall(struct.pack(">I", len(body)) + body)
        hdr = b""
        while len(hdr) < 4:
            ch = sock.recv(4 - len(hdr))
            if not ch:
                raise ConnectionError("Incomplete UDS header")
            hdr += ch
        length = struct.unpack(">I", hdr)[0]
        buf = b""
        while len(buf) < length:
            ch = sock.recv(length - len(buf))
            if not ch:
                raise ConnectionError("Incomplete UDS body")
            buf += ch
    raw = json.loads(buf.decode("utf-8"))
    assert raw.get("error") is None, f"RPC {method} error: {raw}"
    return dict(raw.get("result") or {})


def _spawn_sandbox_daemon(sandbox_dir: Path) -> tuple[subprocess.Popen[bytes], Path]:
    home_fake = sandbox_dir / "home"
    hermes_fake = sandbox_dir / "fake_hermes"
    atlas_dir = hermes_fake / "atlas"
    home_fake.mkdir(parents=True, exist_ok=True)
    atlas_dir.mkdir(parents=True, exist_ok=True)
    real_models = atlas_test_models_dir()
    if real_models.exists() and not (atlas_dir / "models").exists():
        (atlas_dir / "models").symlink_to(real_models)
    if (_CACHE_SRC / "cache").exists() and not (atlas_dir / "cache").exists():
        (atlas_dir / "cache").symlink_to(_CACHE_SRC / "cache")

    sock_path = atlas_dir / "atlas.sock"
    pid_path = atlas_dir / "atlas.pid"
    env = os.environ.copy()
    for leaky in (
        "ATLAS_DATA_DIR",
        "ATLAS_DB_PATH",
        "ATLAS_AUDIT_DIR",
        "ATLAS_AUDIT_PATH",
        "ATLAS_METRICS_DIR",
        "ATLAS_METRICS_PATH",
        "ATLAS_LOCK_PATH",
        "MNEMOSYNE_DB_PATH",
    ):
        env.pop(leaky, None)
    env["PYTHONPATH"] = f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}"
    env.update(
        {
            "HOME": str(home_fake),
            "HERMES_HOME": str(hermes_fake),
            "ATLAS_DIR": str(atlas_dir),
            "ATLAS_SOCKET_PATH": str(sock_path),
            "ATLAS_PID_PATH": str(pid_path),
            "ATLAS_REQUIRE_DISK": "1",
            "ATLAS_HIPPORAG": "1",
        }
    )
    runner = (
        "import asyncio, signal\n"
        "from atlas_memory.runtime.daemon import AtlasDaemon\n"
        "async def _run():\n"
        f"    d = AtlasDaemon.create_default(socket_path={str(sock_path)!r}, pid_path={str(pid_path)!r})\n"
        "    await d.start()\n"
        "    stop_ev = asyncio.Event()\n"
        "    loop = asyncio.get_running_loop()\n"
        "    for sig in (signal.SIGTERM, signal.SIGINT):\n"
        "        loop.add_signal_handler(sig, stop_ev.set)\n"
        "    await stop_ev.wait()\n"
        "    await d.stop()\n"
        "asyncio.run(_run())\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", runner],
        cwd=str(_REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if sock_path.exists():
            try:
                if _rpc(sock_path, "ping", {}, timeout=5.0).get("status") == "ok":
                    return proc, sock_path
            except Exception:
                pass
        time.sleep(0.15)
    proc.kill()
    raise TimeoutError(f"Sandbox daemon failed to start at {sock_path}")


def _stop_sigterm(proc: subprocess.Popen[bytes], grace: float = 15.0) -> int:
    if proc.poll() is not None:
        return int(proc.returncode)
    os.kill(proc.pid, signal.SIGTERM)
    try:
        return int(proc.wait(timeout=grace))
    except subprocess.TimeoutExpired:
        os.kill(proc.pid, signal.SIGKILL)
        return int(proc.wait(timeout=5.0))


def test_sp_t1_typed_msgspec_boundary_contracts(tmp_path: Path) -> None:
    """SP-T1: VectorHit/GraphHit are msgspec.Struct(gc=False), USearch returns list[VectorHit], no dict-glue in candidates."""
    import msgspec

    vec_hit_cls = getattr(models_mod, "VectorHit", None)
    graph_hit_cls = getattr(models_mod, "GraphHit", None)
    assert vec_hit_cls is not None and issubclass(vec_hit_cls, msgspec.Struct)
    assert graph_hit_cls is not None and issubclass(graph_hit_cls, msgspec.Struct)

    expected_fields = {
        "key", "kv_key", "text", "score", "confidence", "timestamp",
        "session_id", "epistemic_status", "is_superseded", "source_type",
        "metadata", "vector", "via_dense", "via_sparse", "sparse_score",
    }
    assert expected_fields.issubset(set(vec_hit_cls.__struct_fields__))

    store = USearchVectorStore(location=str(tmp_path / "vec"), dimension=16)
    q = np.ones(16, dtype=np.float32)
    q /= np.linalg.norm(q)
    store.upsert_sync(
        "fact:sp1:k1",
        q,
        payload={"upsert_key": "fact:sp1:k1", "kv_key": "fact:sp1:k1", "text": "Typed vector contract check"},
    )
    sync_hits = store._execute_vector_search(q, top_k=5, min_similarity=0.1, session_id=None, with_vectors=True)
    assert sync_hits and all(isinstance(h, vec_hit_cls) for h in sync_hits)
    async_hits = asyncio.run(store.search("Typed vector contract check", top_k=5, min_similarity=0.1, query_vector=q, with_vectors=True))
    assert async_hits and all(isinstance(h, vec_hit_cls) for h in async_hits)

    hb = HotBufferPolicy(maxlen=16, ttl_seconds=600)
    hb.update("fact:sp1:hb", "Hot buffer entry check", confidence=0.95)
    active = hb.get_active()
    assert active and all(isinstance(e, models_mod.HotBufferEntry) for e in active)

    for removed in ("_item_get", "_extract_hit_dict", "_extract_hit_obj"):
        assert not hasattr(cand_mod, removed), f"Legacy glue helper {removed!r} still exists in candidates.py"
    fetch_src = inspect.getsource(cand_mod.fetch_hot_buffer_items)
    assert "isinstance(h, dict)" not in fetch_src and "dict(getattr(" not in fetch_src


def test_sp_t2_zero_glue_soa_and_no_duck_attrs() -> None:
    """SP-T2: Vectorized junk_mask_soa exists, duck_attrs.py/opt_attr excised, no unconditional model_validate->model_dump in rpc."""
    junk_fn = getattr(opt_mod, "junk_mask_soa", None)
    assert callable(junk_fn), "math.optimization.junk_mask_soa missing"
    batch = CandidateSoABatch.empty()
    mask = junk_fn(batch)
    assert isinstance(mask, np.ndarray) and mask.dtype == np.bool_

    assert not (_REPO_ROOT / "src" / "atlas_memory" / "runtime" / "duck_attrs.py").exists()
    for pyf in (_REPO_ROOT / "src" / "atlas_memory").rglob("*.py"):
        assert "opt_attr" not in pyf.read_text(encoding="utf-8"), f"opt_attr still present in {pyf}"

    prefetch_src = inspect.getsource(rpc_mod.MemoryController._handle_prefetch)
    assert "RetrievalHit.model_validate" not in prefetch_src


def test_sp_t3_ast_purity_columnar_gate_and_negative_controls() -> None:
    """SP-T3: ast_purity.py enforces columnar purity (0 violations in src/, synthetic dict-glue/getattr/to_pydict rejected)."""
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))
    import ast_purity

    gates = ast_purity.run_all_ast_purity_gates(_REPO_ROOT / "src" / "atlas_memory")
    for rule_name, viols in gates.items():
        assert not viols, f"ast_purity rule {rule_name!r} failed: {viols}"

    scanner = getattr(ast_purity, "scan_columnar_purity_source", None)
    assert callable(scanner), "scan_columnar_purity_source missing in scripts/ast_purity.py"

    bad_snippets = [
        ("getattr_on_record", "cognition/candidates.py", "def f(h):\n    return dict(getattr(h, 'metadata', {}) or {})\n"),
        ("isinstance_dict_in_hot_loop", "cognition/read_pipeline.py", "def _assemble_selection(xs):\n    return [x for x in xs if isinstance(x, dict)]\n"),
        ("opt_attr_call", "runtime/rpc.py", "def g(a):\n    return opt_attr(a, 'x', None)\n"),
        ("unauthorized_to_pydict", "telemetry/pipeline.py", "def h(tbl):\n    return tbl.to_pydict()\n"),
    ]
    for label, rel_path, snippet in bad_snippets:
        viols = scanner(snippet, rel_path)
        assert viols, f"Negative control {label!r} bypassed scan_columnar_purity_source!"


@pytest.mark.requires_encoder
def test_sp_t4_behavioral_parity_and_recall_latency() -> None:
    """SP-T4: Full daemon parity (NEEDS_REVERIFICATION, session isolation, CONFLICT_ESCALATE, OOD) & cold recall latency."""
    sandbox = Path(f"/tmp/atlas-spt4-{uuid.uuid4().hex[:8]}")
    proc = None
    corpus = (
        ("platnosci", "Bramka płatności kartowych używa certyfikatu TLS na porcie 9401", "bramka płatności kartowych", "certyfikat TLS płatności 9401"),
        ("ksiegowosc", "System księgowy generuje faktury VAT w archiwum PDF 9402", "system księgowy faktury VAT", "archiwum PDF księgowy 9402"),
        ("autoryzacja", "Serwer uwierzytelniania OAuth podpisuje tokeny kluczem Ed25519 9403", "serwer uwierzytelniania OAuth", "klucz Ed25519 tokeny 9403"),
        ("magazyn", "Magazyn wysokiego składowania rezerwuje palety kodem kreskowym 9404", "magazyn wysokiego składowania palety", "rezerwacja kodem kreskowym 9404"),
        ("kurier", "Dyspozytor paczek kurierskich planuje trasy dostaw porannych 9405", "dyspozytor paczek kurierskich", "trasy dostaw porannych 9405"),
        ("analityka", "Silnik hurtowni danych agreguje kliknięcia użytkowników co minutę 9406", "silnik hurtowni danych kliknięcia", "agregacja użytkowników co minutę 9406"),
        ("harmonogram", "Planista zadań nocnych uruchamia kopie przyrostowe o północy 9407", "planista zadań nocnych kopie", "zadania przyrostowe o północy 9407"),
        ("powiadomienia", "Kolejka wiadomości SMS wysyła kody potwierdzeń do klientów 9408", "kolejka wiadomości SMS kody", "potwierdzenia SMS do klientów 9408"),
        ("wyszukiwarka", "Indeks pełnotekstowy lematyzuje zapytania polskie przed rankingiem 9409", "indeks pełnotekstowy lematyzuje", "zapytania polskie ranking 9409"),
        ("transkodowanie", "Klaster wideo konwertuje nagrania kamer do formatu HLS 9410", "klaster wideo nagrania kamer", "konwersja formatu HLS 9410"),
        ("webhooki", "Dispatcher zdarzeń HTTP ponawia dostarczenie z wycofaniem wykładniczym 9411", "dispatcher zdarzeń HTTP", "wycofanie wykładnicze dostarczenie 9411"),
        ("audyt", "Rejestr zgodności zapisuje niezmienne sumy kontrolne operacji 9412", "rejestr zgodności sumy kontrolne", "niezmienne operacje audyt 9412"),
        ("sekrety", "Skarbiec kryptograficzny rotuje klucze szyfrowania co tydzień 9413", "skarbiec kryptograficzny klucze", "rotacja kluczy szyfrowania 9413"),
        ("dns", "Lokalny resolver nazw rozwiązuje domeny wewnętrzne bez internetu 9414", "lokalny resolver nazw domeny", "domeny wewnętrzne bez internetu 9414"),
        ("pamiec", "Bufor podręczny przechowuje sesje użytkowników w pamięci operacyjnej 9415", "bufor podręczny sesje użytkowników", "pamięć operacyjna bufor 9415"),
        ("kolejka", "Broker komunikatów gwarantuje kolejność przetwarzania zamówień 9416", "broker komunikatów kolejność", "przetwarzanie zamówień broker 9416"),
        ("balancer", "Równoważnik obciążenia kieruje ruch HTTPS do zdrowych węzłów 9417", "równoważnik obciążenia ruch HTTPS", "zdrowe węzły balancer 9417"),
        ("metryki", "Kolektor telemetrii zbiera histogramy opóźnień dyskowych NVMe 9418", "kolektor telemetrii histogramy", "opóźnienia dyskowe NVMe 9418"),
        ("migawki", "Archiwum migawek ZFS replikuje wolumeny na zapasową macierz 9419", "archiwum migawek ZFS wolumeny", "zapasowa macierz migawki 9419"),
        ("brzeg", "Węzeł brzegowy filtruje złośliwy ruch przed wejściem do klastra 9420", "węzeł brzegowy złośliwy ruch", "filtrowanie przed wejściem do klastra 9420"),
    )
    try:
        proc, sock_path = _spawn_sandbox_daemon(sandbox)
        # Routine cluster (20 distinct Polish facts) + cross-session isolated facts (10) + premise/dep chain (2) + 10 conflicts
        for slug, text, _q1, _q2 in corpus:
            _rpc(
                sock_path,
                "remember",
                {
                    "key": f"fact:sp4:{slug}",
                    "value": text,
                    "confidence": 0.90,
                    "session_id": "s_sp4",
                },
            )
        for i in range(10):
            _rpc(
                sock_path,
                "remember",
                {
                    "key": f"fact:sp4:priv{i:02d}",
                    "value": f"Private token vault_secret_{i:02d} in isolated session",
                    "confidence": 0.90,
                    "session_id": "s_priv",
                },
            )
        _rpc(sock_path, "remember", {"key": "fact:sp4:prem", "predicate": "note", "value": "primary router alpha-1", "confidence": 0.88, "session_id": "s_sp4"})
        _rpc(
            sock_path,
            "remember",
            {"key": "fact:sp4:dep", "predicate": "note", "value": "worker depends on primary router alpha-1", "premises": ["fact:sp4:prem"], "confidence": 0.92, "session_id": "s_sp4"},
        )
        _rpc(
            sock_path,
            "remember",
            {"key": "fact:sp4:prem", "predicate": "note", "value": "primary router switched beta-2", "confidence": 0.99, "is_belief_revision": True, "session_id": "s_sp4"},
        )
        for j in range(10):
            k = f"fact:sp4:conf{j}"
            _rpc(sock_path, "remember", {"key": k, "predicate": "note", "value": f"cfg_{j} mode_A", "confidence": 0.91, "session_id": "s_sp4"})
            _rpc(sock_path, "remember", {"key": k, "predicate": "note", "value": f"cfg_{j} mode_B", "confidence": 0.90, "session_id": "s_sp4"})

        # 40 cold unique recall queries across the 20 distinct topics
        recall_ms: list[float] = []
        gather_ms: list[float] = []
        routine_hits = 0
        for q_idx in range(40):
            idx = q_idx % len(corpus)
            slug, _text, q1, q2 = corpus[idx]
            q_str = q1 if q_idx < 20 else q2
            res = _rpc(
                sock_path,
                "recall",
                {"query": q_str, "session_id": "s_sp4", "limit": 4},
            )
            recall_ms.append(float(res.get("latency_ms") or 0.0))
            spans = res.get("spans_ms") or {}
            if "gather_candidates" in spans:
                gather_ms.append(float(spans["gather_candidates"]))
            if any(str(r.get("key") or "") == f"fact:sp4:{slug}" for r in (res.get("records") or [])):
                routine_hits += 1
        assert routine_hits == 40, f"Expected 40/40 routine hits, got {routine_hits}/40"

        # NEEDS_REVERIFICATION check
        dep_res = _rpc(sock_path, "recall", {"query": "worker depends on primary router", "session_id": "s_sp4", "limit": 5, "force": True})
        dep_recs = [r for r in (dep_res.get("records") or []) if str(r.get("key") or "").startswith("fact:sp4:dep")]
        assert dep_recs and dep_recs[0].get("epistemic_status") == "NEEDS_REVERIFICATION"

        # Session isolation check (s_sp4 must NOT see s_priv)
        priv_res = _rpc(sock_path, "recall", {"query": "Private token vault_secret_03", "session_id": "s_sp4", "limit": 4})
        assert not any("vault_secret_03" in str(r.get("object") or "") for r in (priv_res.get("records") or []))

        # 10 conflict recalls -> 10/10 CONFLICT_ESCALATE
        for j in range(10):
            cr = _rpc(sock_path, "recall", {"query": f"cfg_{j} mode_A mode_B", "session_id": "s_sp4", "limit": 4, "force": True})
            assert cr.get("decision_state") == "CONFLICT_ESCALATE", f"Conflict {j} did not escalate: {cr.get('decision_state')}"

        # 10 OOD recalls -> 0 routine hits
        for j in range(10):
            ood = _rpc(sock_path, "recall", {"query": f"xyzzy_plugh_qzx_{j} klystron_{j}", "session_id": "s_sp4", "limit": 4})
            assert int(ood.get("count") or 0) == 0 or bool(ood.get("skipped")), f"OOD {j} unexpectedly admitted records: {ood}"

        gather_p50 = round(statistics.median(gather_ms), 3) if gather_ms else 0.0
        p50 = round(statistics.median(recall_ms), 3) if recall_ms else 0.0
        print(f"SP_T4_LATENCY: gather_p50_ms={gather_p50} recall_p50_ms={p50} max_ms={round(max(recall_ms), 3)}", flush=True)
    finally:
        if proc is not None:
            _stop_sigterm(proc)
        shutil.rmtree(sandbox, ignore_errors=True)
