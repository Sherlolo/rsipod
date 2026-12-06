---
name: rsipod
description: Guide for navigating the RSIPod codebase, using the in-process live-reload Python API and local CLI, distinguishing normal fail-closed boundary refusals from real framework bugs, and escalating across restart boundaries.
---

# RSIPod Codebase & Live-Reload Guide

RSIPod keeps an ML engine's startup state, model weights, and compiled state warm in memory so code edits swap in milliseconds to seconds instead of paying a cold restart.

## 1. Four-Layer Architecture

```
  [ Python Caller / Conformance Suite ]  <-- INTERFACE v0 five verbs (install, check, reset, uninstall, status)
                   │
  Layer 1: Runtime Library & CLI  core/rsipod/  (BaseLab, RecaptureCoordinator, graph_kernels, services S1-S5, CLI)
                   │
  Layer 2: Hot-Reload Kernel      core/kernel/  (pure-Python stdlib: swap, jit, reinit, journal, witness, Session)
                   │
  Layer 3: Warm & Process Substrate  core/rsipod/warm/ + core/forksafe.py
                   │                 (WeightStore, RecoveryDriver, Dynamo GMS/Snapshot, pre-fork CUDA guards)
  Layer 4: Thin Engine Adapters   repos/<engine>/  (engine-specific hooks + services; zero cross-engine imports)
```

- **Layer 1 — Runtime Library & CLI ([`core/rsipod/`](../../../core/rsipod/README.md)):** Engine-agnostic `BaseLab`, `RecaptureCoordinator`, Tier-A `graph_kernels`, shared state services (`S1`–`S5`), `doctor.py`, and local CLI (`list`, `conformance`, `doctor`).
- **Layer 2 — Hot-Reload Kernel ([`core/kernel/`](../../../core/kernel/README.md)):** Pure-Python stdlib transaction kernel importing zero ML frameworks:
  - AST target analysis & `R0` bytecode swap (`swap.py`), `@triton.jit` in-place rebuild & caller invalidation (`jit.py`), literal constructor reinit (`reinit.py`), GC heap locator (`locate.py`).
  - Reversible undo log (`journal.py`), two-ledger `live` vs. `capture` execution proof (`witness.py`), policy & findings (`findings.py`).
  - Two-phase step-gap coordinator (`coordinator.py`), `Session` state machine (`session.py`), deterministic SHA-256 identity (`identity.py`), and `ReceiptWriter` (`receipt.py`).
- **Layer 3 — Warm Recovery & Process Substrate ([`core/rsipod/warm/`](../../../core/rsipod/warm/README.md) & [`core/forksafe.py`](../../../core/forksafe.py)):** Separates sub-second live edits from weight residency and crash recovery via `WeightStore` (`DiskStore`, `DynamoGmsStore`), `RecoveryDriver` (`DefaultRespawnDriver`, `StandbyShadowDriver`, `DynamoK8sSnapshotDriver`), and pre-fork NVML, Triton, and CuTe DSL CUDA guards (`forksafe.py`).
- **Layer 4 — Thin Engine Adapters ([`repos/`](../../../repos/README.md)):** Per-engine `LabUnderTest` adapters (`repos/<engine>/adapter/`) and optional restart/weight services (`services/`). Engine code must never import from another `repos/<other>/`.
- **Cross-Cutting Verification:**
  - Kernel TLA+ protocol specs in [`core/kernel/formal/`](../../../core/kernel/formal/README.md).
  - Adapter conformance tests in [`core/conformance/`](../../../core/conformance/README.md) (`c0`–`c10`).

### Fixed Interface Verbs ([`core/INTERFACE.md`](../../../core/INTERFACE.md))

| Verb | Purpose | Key Reply Fields |
|---|---|---|
| `install(patch)` | Two-phase atomic stage + bind across all ranks (`files`, optional `accept`, `undo_resets`, `rebuild`). | `ok`, `id`, `outcome` (`committed \| aborted \| rolled_back \| refused \| in-doubt`), `mechanisms`, `findings`, `cost_s` |
| `check(workload)` | Run probe workload inside the warm engine. | `ok`, `output`, `proven` (`True \| False \| None`), `witness`, `findings`, `cost_s` |
| `reset(kind)` | `kind="state"` clears volatile caches/RNG/buffers; `kind="respawn"` restarts workers from warm caches and clears poison. | `ok`, `reset`, `cost_s` |
| `uninstall(id)` | Journaled revert of `id` (default newest) and any later stacked transactions. | `ok`, `undone`, `state` (`base \| edited \| poisoned`), `cost_s` |
| `status()` | Report live session state, active txns, code identity digest, and poison/recovery flags. | `ok`, `state`, `txns`, `fingerprint`, `poison`, `incarnation`, `recovery_required`, `identity` |

## 2. Repository Directory Map

| Path | Contents & Ownership |
|---|---|
| [`core/kernel/`](../../../core/kernel/README.md) | Pure-Python transaction kernel (`swap`, `jit`, `reinit`, `locate`, `journal`, `witness`, `findings`, `coordinator`, `session`, `receipt`, `identity`, `toy_lab.py`) and `formal/` TLA+ protocol specs. |
| [`core/rsipod/`](../../../core/rsipod/README.md) | Stdlib runtime kit (`BaseLab`, `RecaptureCoordinator`, `RoleEndpoint`, `graph_kernels`), shared state services (`S1`–`S5`), `doctor.py`, and local CLI (`list`, `conformance`, `doctor`). |
| [`core/rsipod/warm/`](../../../core/rsipod/warm/README.md) | Pluggable `WeightStore` (`dynamo_gms.py`, `weight_store.py`) and `RecoveryDriver` (`recovery.py`, `snapshot_contract.py`, `types.py`). |
| [`core/conformance/`](../../../core/conformance/README.md) | Adapter conformance suite (`c0`–`c10` cases in `cases.py`) and `LabUnderTest` contract (`lab.py`). |
| [`core/forksafe.py`](../../../core/forksafe.py) | Pre-fork CUDA/NVML/Triton/CuTe DSL guards and bad-fork poison checks for engine zygote servers. |
| [`repos/vllm/`](../../../repos/vllm/README.md) | vLLM live adapter (`adapter/`, `services/`, `docs/`, `kb/`, `examples/`, `tools/`). |
| [`repos/sglang/`](../../../repos/sglang/README.md) | SGLang live adapter (`adapter/`, `services/`, `docs/`, `kb/`). |
| [`docs/`](../../../docs/README.md) | Framework design docs (`quickstart.md`, `concepts.md`, `engines.md`, `mechanisms.md`, `kernels-and-graphs.md`, `services.md`, `lessons.md`). |
| [`template/`](../../../template/README.md) | Onboarding scaffold (`template/`) for adding a new engine under `repos/<new-engine>/`. |

## 3. Running Local Diagnostics & Python API

```sh
python3 -m rsipod doctor                            # lazy-import lab probe + environment preflight
python3 -m rsipod list                              # discover toy, template, and repos/<engine>/ labs
python3 -m rsipod conformance <engine> [--real]     # run conformance suite (--only CASE to filter)
python3 -m unittest discover -s kernel -t . -v      # kernel golden suite on CPU (stdlib only)
python3 -m unittest discover -s rsipod -t . -v      # runtime kit, BaseLab, services, CLI tests
```

## 4. Normal Fail-Closed Refusal vs. Real Bug Triage

A live adapter fails closed by design (`ok: false`, `outcome: "refused"` or `"aborted"`). Read `findings` (`check`, `observed`, `expected`, `why`, `actions`, `route`, `overridable`) to distinguish expected boundary refusals from framework bugs:

| Symptom / Signal | Expected Fail-Closed Refusal (Normal) | Real Framework Bug (Escalate & Fix) |
|---|---|---|
| **Weight, allocator, or load-time layout edit** | Refused with `new_fields`, `constructor_edit`, `outside_changes`, or `removed_definition`. | Mutates module text while live objects/weights keep old layout, or crashes mid-step without refusing. |
| **Static CUDA graph or Triton signature change** | Refused with `captured_target` (unless accepted or `R1` recaptured) or `jit_target` (signature/decorator changed). | Swaps Python wrapper only, reports `proven: true` from capture hits, or leaves stale device code active. |
| **Startup logic, launch flags, or env vars** | Refused as outside live-swappable definitions; requires warm respawn / restart boundary. | Reports `committed` even though the edited startup path cannot execute until restart. |
| **Duplicate `txn` ID, stale base, or no-op** | Refused before mutating state: `patch_invalid`, `base_mismatch`, or `empty_change`. | Re-applies a prior `txn` ID, silently overwrites edits, or commits a no-op patch as `ok: true`. |
| **Fault, poison, or failed rollback** | Refuses `install` (`session_poisoned`) and `uninstall` (`recovery_required: true`) until `reset("respawn")`. | Missing witness execution on a pass, split-rank commit, silent swallow on partial rollback, or stale incarnation acceptance. |

### Restart-Boundary Escalation

1. **In-place Python / Triton (`R0`):** Function bodies, `@triton.jit` kernel bodies, and literal `constructor_reinit` (`swap.py`, `jit.py`, `reinit.py`).
2. **In-place CUDA graph / native (`R1` / Tier A):** Selective graph recapture (`RecaptureCoordinator`), in-place Triton kernel-node swap (`graph_kernels.py`), or versioned `.cu` side-library reload.
3. **In-process rebuild / reshard:** Re-import edited modules and rebuild live holders, or CUDA-IPC TP/EP reshard.
4. **Warm respawn / snapshot:** `forksafe` zygote + IPC weight holder, Dynamo GMS RO or Standby Shadow promotion (`lab.reset("respawn")`), or CRIU + `cuda-checkpoint` snapshot restore.
