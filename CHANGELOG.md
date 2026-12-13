# ATLAS Memory 4.0.0 — Cognitive Memory Stack

ATLAS Memory 4.0.0 is a ground-up consolidation of the cognitive memory substrate. The 17 overlapping packages of the V3 line are replaced by six ring-ordered packages — `spec`, `math`, `substrate`, `cognition`, `telemetry`, and `runtime` — containing 82 non-`__init__` modules (90 Python source files total, ~82.2k lines of code). Every stage of the memory lifecycle has a single named owner with an enforced contract: typed `msgspec` / PyArrow contracts at the boundary, transactional persistence underneath, explicit mathematics for every inference stage, a cognitive cycle that consumes them, columnar telemetry that observes all of it, and a Unix-domain-socket daemon that wires it together. Legacy module paths are deleted, not aliased.

## Release shape

| Ring | Package | Modules | Responsibility |
|:--|:--|--:|:--|
| 0 | `spec` | 11 | Contracts: data models, typed bus, events, protocols, paths, artifacts, errors |
| 1 | `math` | 17 | Inference engines: causal discovery, Bayesian/do-calculus, manifolds, MCTS, PPR, SMT |
| 2 | `substrate` | 23 | Persistence: unified write path, ACID KV, WAL audit, graph store, lakehouse, vectors |
| 3 | `cognition` | 12 | Cognitive cycle: ingest, retrieval, arbitration, write envelope, sleep, SOP baking |
| 4 | `telemetry` | 6 | Observability: Arrow ring, schemas, pipelines, verifier, logging sink |
| 5 | `runtime` | 13 | Execution: daemon, JSON-RPC, boot DAG, Hermes integration, native C++23 loader |

**Scope:** Consolidated 4.0.0 release over `v3.0.0` (2026-09-01 → 2026-12-13); `tests/` comprises 91 Python files (~31.3k lines of test code).

## Why a ring architecture

Dependencies point strictly one way: `spec → math → substrate → cognition → telemetry → runtime`. Ring 0 knows nothing about persistence; Ring 1 imports only contracts and numeric kernels; Ring 2 owns every byte that touches disk; Ring 3 decides *what* to remember and retrieve; Ring 4 observes without polluting the hot path; Ring 5 is the only layer allowed to own OS processes and wire JSON serialization. The package graph is enforced mechanically on every static gate run: 16 AST purity rules (with zero residual ledger) plus a Tarjan strongly-connected-component audit fail the build on cycles, back-edges, dict-glue shims, or contract violations.

## Ring 0 — `spec` (contracts)

- **`models`** — canonical data models for telemetry snapshots, retrieval SoA, and RPC wire schemas. One definition per concept, imported everywhere.
- **`bus`** — the typed data bus (`WriteCommand`, `WriteReceipt`, `SmtClaim`, `ConfidenceUpdate`, `RecallReceipt`, `SleepCycleReceipt`, `OedProbeRecommendation`, `ProceduralBakeReceipt`, `CausalEdge`, `EpistemicStatus`, `ProvenanceGrade`), locked with `frozen=True` and `forbid_unknown_fields=True`.
- **`contracts`** — strict typed boundary envelopes plus a read-path mutation guard, so a caller cannot mutate what it was only allowed to read.
- **`events`** — typed telemetry event contracts with canonical SoA table specs; each schema is declared once and reused by writers and readers.
- **`protocols`** — dependency-inversion protocols for telemetry and calibration, allowing Ring 3 to depend on abstractions rather than concrete implementations.
- **`text`** — pure deterministic serialization, hashing, text normalization, EAV coordinates, and in-memory registries. No I/O, no side effects.
- **`paths`** — a single path-resolution choke point and a pure runtime configuration model; no module elsewhere constructs its own data path.
- **`constants`** — single source of truth for substrate constants (thresholds, widths, port-free identifiers).
- **`artifacts`** — offline artifact manifest and SHA-256 lockfile verifier: zero network, zero external dependencies, fail-closed on mismatch.
- **`errors`** — typed fail-fast exception hierarchy; every raised error carries a domain class.
- **`read_quiescence`** — the shared read-activity signal used by the read pipeline and the sleep watcher to coordinate without locks.

## Ring 1 — `math` (inference engines)

- **`causal`** — semantic risk assessment, Friston free-energy scoring, a MALA causal annealer, and a what-if engine for counterfactual queries.
- **`causal_discovery`** — NOTEARS continuous acyclic structure learning over `CAUSAL_EDGE_ARROW_SCHEMA` Arrow tables.
- **`causal_bn`** — Pearl do-calculus and active experimental design (`OedProbeRecommendation`) via pyAgrum.
- **`causal_risk`** — typed action-risk grammar plus a centered dense+lexical semantic risk assessor.
- **`ppr`** — HippoRAG 2 personalized PageRank with a tunneled seed selector for multi-hop retrieval.
- **`inference`** — Bayesian precision weighting, an epistemic optimizer, and PAVA isotonic calibration of confidence.
- **`dynamics`** — L1-JEPA hierarchical dynamics on a Hopfield manifold (`C`-contiguous `np.ndarray[float32]`), giving the working layer a learned state-transition model rather than a cache.
- **`lie_jepa`** — action-conditioned bilinear Lie-algebra `so(d)` JEPA transitions.
- **`manifolds`** — spherical manifolds, Riemannian operations, Stiefel projection, and a structural fallback encoder when ONNX artifacts are absent in degraded mode.
- **`mcts`** — System-2 latent Monte Carlo tree search on the `S^31` manifold.
- **`optimization`** — BM25/DBSF retrieval fusion, 0/1 knapsack packing over columnar SoA batches, salience decay, fiber clustering.
- **`symbolic`** — Z3 SMT epistemic consistency checking (`SmtClaim`) and CTMS entailment proving; contradictions are detected rather than averaged away.
- **`streaming`** — O(1) concept-drift monitoring via ADWIN/PageHinkley.
- **`optimal_transport`** — Gromov-Wasserstein structural isometry and optimal transport through POT.
- **`ttt`** — L0 test-time-training fast weights.
- **`tier0`** — zero-copy data carrier and BLAS kernels without Python glue.
- **`bridge`** — native C++23 (`-std=c++23`) `std::mdspan` kernels for hot numeric paths, compiled and cached on demand.

## Ring 2 — `substrate` (persistence)

- **`write_path`** — the single unified epistemic write path (`write_command(WriteCommand) -> WriteReceipt`): KV, vector, and graph choke point.
- **`write_tx`** — epistemic write transaction context, Doyle JTMS, and saga projector. Multi-store writes either commit together or compensate.
- **`kv_wal`** — verified KV store with SQLite WAL semantics and a SHA-256 hash-chained audit ledger (`atlas_audit.db`).
- **`state_repo`** — SQLite WAL connection manager, state repository, FTS5 federation surface, saga intents, and canonical `export_kv_snapshot_arrow()`.
- **`audit_wal`** — append-only audit ledger repository plus federation primitives.
- **`checkpoints`** — PyArrow Parquet trajectory buffers with atomic Zstd/JSON checkpointing.
- **`belief_revision`** — Popperian supersede wiring and the JTMS cascade routed through explicit write seams.
- **`hot_buffer`** — L1 hot buffer, session tracker, and incremental write-wave delta queue.
- **`vector_index`** — USearch disk HNSW vector store plus the PolDense-68M ONNX dense encoder.
- **`onnx_relex`** — zero-torch ONNX relation-extraction adapter with explicit degradation when local model weights are absent.
- **`arrow_causal`** — the Arrow layer of the typed bus (`CAUSAL_EDGE_ARROW_SCHEMA`): causal tables as columnar artifacts with explicit polarity.
- **`lakehouse`** — zero-copy cognitive lakehouse over Arrow + DuckDB + Polars + LadybugDB.
- **`ram_graph`** — rustworkx-backed canonical in-memory multigraph.
- **`graph_store`** — LadybugDB persistent graph store, decomposed into seven focused modules (`core`, `schema`, `migration`, `hydrator`, `queries`, `orphan_gc`, `io_parquet`).
- **`saga_compensation`** — compensation primitives: vector snapshots, KV rollback, and compensating store dispatch.

## Ring 3 — `cognition` (the cognitive cycle)

- **`ingest`** — incremental Mnemosyne Markdown and memory-bridge ingestion with idempotent watermarks.
- **`candidates`** — multi-channel retrieval candidate gathering (`CANDIDATE_SOA_ARROW_SCHEMA` over KV, vector, graph, FTS, PPR).
- **`read_pipeline`** — the unified prefetch engine, policy gate, columnar knapsack packing, `RecallReceipt` emitter, and render pipeline.
- **`render`** — retrieval prompt rendering and cognitive framing.
- **`arbiter`** — epistemic conflict arbitration (`apply_epistemic_update`, `SmtClaim` active filtering, identity-first supersession).
- **`write_pipeline`** — the epistemic write envelope and memory orchestrator; every mutation is validated before reaching Ring 2.
- **`engine`** — the `HybridMemoryEngine` facade wiring cognitive and substrate rings without cross-ring leaks.
- **`active_sensing`** — Friston active-sensing engine, predictive coder, and asynchronous shadow worker.
- **`oed_loop`** — autonomous active optimal-experiment-design loop emitting typed `OedProbeRecommendation` envelopes.
- **`sleep_pipeline`** — declarative consolidation (`SleepCycleReceipt`) with MALA annealing, NOTEARS causal discovery, MDL compression, and audit linkage.
- **`sop_baker`** — AST safety scanner, autonomous skill compiler, and procedural sleep baker returning `ProceduralBakeReceipt`.
- **`nlp`** — Polish/English morphology, spaCy integration (`pl_core_news_sm`, `en_core_web_sm`), OpenIE triples, and domain rules.

## Ring 4 — `telemetry` (observability)

- **`arrow_ring`** — unified zero-copy SoA Arrow ring, Arrow IPC write-ahead log, and Zstd Parquet sink.
- **`schemas`** — frozen `msgspec` telemetry schemas with single-producer ownership.
- **`pipeline`** — zero-copy bytes ring, background I/O writer, and O(1) streaming statistics.
- **`logging_sink`** — structured logging sink with async-safe `ContextVar` coalescing and `TelemetrySink` dependency injection.
- **`verifier`** — daemon stats verification and a read-only 18-module boot verification pass.
- **`presentation`** — human-facing console/report renderers kept off the RPC hot path.

## Ring 5 — `runtime` (execution & integration)

- **`daemon`** — `AtlasDaemon` Unix-domain-socket JSON-RPC 2.0 server (`atlas.sock`), framing, and strict wire shell.
- **`boot`** — process bootstrap, resource hydration, C++23 kernel wiring, and dependency-injection composition root.
- **`boot_dag`** — declarative topological boot DAG with an algebraic system-health reducer.
- **`rpc`** — JSON-RPC 2.0 dispatcher and memory RPC controllers constructing `WriteCommand` at `from_wire()` and serializing `to_wire()` only on exit.
- **`rpc_handlers`** — causal, what-if, and active-sensing RPC controllers.
- **`rpc_sleep`** — sleep consolidation, causal discovery, and skill-bake RPC controllers.
- **`rpc_feedback`** — pure task-feedback payload normalization under an explicit contract.
- **`ipc_client`** — Unix-domain-socket async/sync connection-pool client.
- **`hermes_plugin`** — native Hermes `AtlasMemoryProvider` with offline parity dispatch.
- **`hermes_tools`** — Hermes Agent tool schemas (`atlas_recall`, `atlas_remember`, `atlas_what_if`, `atlas_suspend`, `atlas_unseal`, `commit_observation`, etc.) and session hooks.
- **`hermes_bridge`** — Mnemosyne bridge and trajectory extractor.
- **`cpp23_loader`** — C++23 shared-library compiler, cache manager, and loader.
- **`thread_env`** — pre-import thread-budget environment guard bounding native thread pools before imports.

## Cross-cutting invariants

1. **One write path.** KV, vector, and graph mutations are routed through `substrate/write_path`; AST purity rules (16 rules, zero residual ledger) and the strict write trap keep callers on that choke point.
2. **Typed bus & wire-only shell.** Data crossing domain rings moves as frozen `msgspec.Struct(forbid_unknown_fields=True)` control-plane envelopes, `pa.Table` Arrow frames, or `C`-contiguous `np.ndarray[float32]` tensors; dict/JSON translation lives exclusively at the Wire Shell / I/O codecs.
3. **One audit chain.** The audit ledger (`atlas_audit.db`) is SHA-256 hash-chained and verifiable offline (`atlas_verify_chain`).
4. **Read-only boot verification.** The 18-module boot pass is read-only and reports loaded state without side effects.
5. **Declared artifact policy.** Strict-mode boot enforces `artifacts/models_manifest.json` SHA-256 locks and rejects missing model directories; the ONNX relation-extraction adapter (`onnx_relex`) and fallback manifolds define explicit degradation paths when optional weights are absent.

## Performance & efficiency

- **Columnar streams.** Arrow/Polars/DuckDB on analytics and retrieval candidate paths (`CANDIDATE_SOA_ARROW_SCHEMA`), Arrow IPC on telemetry WAL, Parquet on disk.
- **Zero-copy & float32.** `__arrow_c_stream__` hand-off, `C`-contiguous `np.float32` vectors across `dynamics.py` / `vector_index.py` / `mcts.py`, and preallocated SoA telemetry rings (`u8`/`u16` enums).
- **Native numerics.** C++23 `std::mdspan` kernels, vectorized BLAS operations, and pre-import thread limits (`OMP`/`OPENBLAS`/`POLARS`/`RAYON` pinned in `thread_env` & `pyproject.toml`).
- **Measured artifacts.** Offline SHA-256 model locks live in `artifacts/models_manifest.json`; runtime analytics and telemetry baselines are generated out-of-band via `pixi run ds`.

## Security posture

- **Delete guard.** Centralized deletion choke point (`security` / `write_path`) blocking protected prefixes and maintaining SHA-256 audit entries.
- **Strict models.** Strict boot validates `artifacts/models_manifest.json` without network calls; ONNX relation-extraction (`onnx_relex`) degrades explicitly when optional weights are omitted.
- **PII gate (`pii-gate --all`).** Enforced across `src/`, `tests/`, `scripts/`, `scripts-integration/`, `CHANGELOG.md`, and `README.md` with 0 hard/soft infrastructure or user-path leaks.
- **Secret scanning.** CI runs TruffleHog (`--results=verified,unknown`) alongside the full static gate (`ruff`, 16-rule `ast_purity.py`, `check_attr_safety.py`, `pii_gate.py`).

## Breaking changes & Migration Guide

| Change | Impact | Migration |
|:--|:--|:--|
| Python `>=3.14,<3.15` | Older Python interpreters unsupported | Run via `pixi` or Python 3.14 (`cp314`) |
| Package layout: 17 → 6 | Legacy import paths removed without shims | Map imports per the Migration Guide below |
| Strict modes default-on | Undeclared models and raw dict writes refused | Provision `models_manifest.json` artifacts; use `WriteCommand` / `AtlasDaemon` RPC |
| Supersede & audit split | Separate `atlas_audit.db` ledger | Query `atlas_verify_chain` / `VerifiedKVStore` audit API |
| Encoder artifacts out-of-band | PolDense-68M not bundled in wheels | Run `pixi run bootstrap --repair` locally, or `-m "not requires_encoder"` in airgapped/CI |

### Legacy Package → 6-Ring Layout Mapping

| Legacy V3 Module / Package | V4.0.0 Ring & Module |
|:--|:--|
| `atlas_memory.core.*`, `atlas_memory.models` | `atlas_memory.spec.{models, contracts, text, paths, constants, bus}` |
| `atlas_memory.core.telemetry_ring` | `atlas_memory.telemetry.{arrow_ring, schemas, pipeline}` |
| `atlas_memory.l0_dynamic.*` | `atlas_memory.math.ttt` |
| `atlas_memory.l1_working.*` (JEPA, trajectories, hot buffer) | `atlas_memory.math.dynamics`, `atlas_memory.substrate.{checkpoints, hot_buffer}` |
| `atlas_memory.l2_semantic.*` (KV, Kùzu/Ladybug, Qdrant/USearch) | `atlas_memory.substrate.{kv_wal, state_repo, audit_wal, graph_store, vector_index, write_path}` |
| `atlas_memory.l3_procedural.*` | `atlas_memory.cognition.{sleep_pipeline, sop_baker}` |
| `atlas_memory.causal.*` | `atlas_memory.math.{causal, causal_discovery, causal_bn, causal_risk}` |
| `atlas_memory.cognitive.*`, `engine.py`, `orchestrator.py` | `atlas_memory.cognition.{engine, read_pipeline, write_pipeline, arbiter, candidates, ingest}` |
| `atlas_memory.server.*`, `ipc.*` | `atlas_memory.runtime.{daemon, boot, boot_dag, rpc, rpc_handlers, rpc_sleep, ipc_client}` |
| `atlas_memory.hermes.*` | `atlas_memory.runtime.{hermes_plugin, hermes_tools, hermes_bridge}` |

## Operational notes

- Entry point: `atlas-daemon`. The daemon speaks JSON-RPC 2.0 over a Unix domain socket under `$ATLAS_DIR/atlas.sock`.
- Strict-mode boot is fail-closed against `artifacts/models_manifest.json` (an unverified manifest or missing mandatory model halts boot unless `--allow-degraded` is explicitly selected); optional modules such as `onnx_relex` and fallback manifolds define explicit degradation paths.
- Telemetry is written columnar (Arrow IPC WAL → Zstd Parquet); offline analytics (`pixi run ds`) read Parquet and SQLite stores strictly read-only (`?mode=ro`).
- Sleep consolidation is interruptible and negotiates quiescence with the active read pipeline.

## Quality gates

- Static gates (`pixi run gate:static`): PASS — `ruff check src/ tests/ scripts/` clean, `ast_purity.py` (`16 rules, 0 violations`), `check_attr_safety.py` (`0` violations across `90` files), `pii_gate.py --all` (`0` hits across `245` files including `CHANGELOG.md`).
- Local test suite with PolDense-68M (`pixi run test` + `pixi run test:slow`): `561` fast passed + `24` slow passed = **`585 passed, 0 failed`**.
- Hermetic CI-simulated suite without PolDense-68M (`-m "not slow and not requires_encoder"`): **`503 passed, 82 deselected, 0 failed`** (locally measured; absolute wall-clock budgets — the T2 Pearl-L3 latency pair and the G-1 `gather_candidates` p50/p95 SLA — live in `slow`-marked tests, the functional contracts stay hermetic).
- Packaging & Doctor: `pixi run doctor` and `pixi run doctor:ci` (`100/100`), Python `3.14` wheel & sdist build configured in [ci.yml](.github/workflows/ci.yml).
- Native C++23 kernels require a libstdc++ that ships `std::mdspan` (GCC `16` or newer). GCC `15.x` has no `<mdspan>` header, so `math/cpp23/stiefel_manifold.hpp` cannot compile and the whole SIMD/SoA path degrades to `lib is None`; the workspace pins `gxx_linux-64 >= 16` so CI runners get a matching toolchain. The non-blocking `C++23 Toolchain Diagnostics` step reports the compiler build, the header probes and the real loader result for every runner.
- CI on `release/v4.0.0` at `a2e06a4`: **green** — Semantic & Cognitive Test Suite `504` tests, `0 failed`, `0 errors`, `20 skipped` in `319.8 s`; `cpp23 kernel loaded: True`; Hygiene, Security, Governance and Packaging jobs passed, CI Status Gate passed, `Publish GitHub Release` correctly skipped on a branch push. Tag `v4.0.0` → `d3429f9` run green as well; a re-run of the identical `d3429f9` tree on `main` (run `49156701263`) then failed a single wall-clock case (`gather p95=18.27 ms` vs `15 ms`) — same commit, opposite verdicts, so the budget moved to the `slow` set with the threshold untouched.
