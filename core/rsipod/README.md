# rsipod: stdlib live-reload runtime kit

An engine **adapter** (`lab`) implements [`INTERFACE.md`](../INTERFACE.md) directly in Python for a target ML engine. `core/rsipod/` provides the shared, zero-dependency standard-library building blocks that adapters build on—without importing any ML framework.

## Local CLI

```sh
# from core (or with the package installed: `rsipod ...`)
python3 -m rsipod list                          # discover toy, template, and repo adapters
python3 -m rsipod doctor                        # lazy-import & preflight environment diagnostics
python3 -m rsipod conformance toy               # run c0-c10 on the CPU toy lab
python3 -m rsipod conformance vllm --real -- --help
```

## Python Library Usage

Drive any `LabUnderTest` (such as `ToyLab`, `VllmLab`, or `SglangLab`) directly in Python:

```python
from kernel.toy_lab import ToyLab

lab = ToyLab()
try:
    base = lab.check()
    reply = lab.install({"files": {"toy.ops": new_source_text}})
    if reply["outcome"] == "committed":
        checked = lab.check()        # output, proven, witness, cost_s
        lab.uninstall()              # journaled rollback to base
finally:
    lab.close()
```

## What a patch is

`install` takes **the full new text of each changed module**:

```json
{"files": {"toy.ops": "<whole new file>"}, "accept": [], "undo_resets": []}
```

The kernel finds the changed functions itself from the two texts and refuses a patch whose base no longer matches what runs (`base_mismatch`). Labs built on `BaseLab` also accept `{"diff": "<unified diff>"}`; the lab applies it to its live text with `git apply` and refuses as `patch_invalid` when it does not apply.

An edit to code that runs inside captured CUDA graphs changes nothing until the graphs are captured again. A lab that supports selective recapture (vLLM, SGLang) accepts `"rebuild": ["R1"]` and an optional `"r1": {"modes": [...], "sizes": [...]}` in the patch, recapturing in the commit step gap and restoring prior graphs on `uninstall`.

## Keeping edits across a respawn

`lab.reset("respawn")` restarts the worker group and, by default, drops installed edits (`keep="none"`). Passing `keep="all"` or a specific transaction ID replays kept edits in order after respawn, stopping on the first failure and reporting any `dropped` transactions.

## Components

- `lab.py`: `BaseLab`, `RecaptureCoordinator`, and `RoleEndpoint` for building engine adapters cleanly.
- `graph_kernels.py`: engine-agnostic part of Tier A (Triton kernel-node pointer swap inside captured CUDA graphs): `keep_graph`, commit-time Triton snapshot, recompile, launch ABI check, and node scan/patch. Engine-specific wiring stays in `repos/vllm/adapter/pointer_swap.py` and `repos/sglang/adapter/tier_a.py`.
- `warm/`: pluggable `WeightStore` (`DiskStore`, `DynamoGmsStore`) and `RecoveryDriver` (`DefaultRespawnDriver`, `StandbyShadowDriver`, `DynamoK8sSnapshotDriver`).
- `services/`: single-engine state services (`S1` memory, `S2` zygote, `S3` compile cache, `S4` auxiliary stages, `S5` buffers).
- `ipc.py`, `proc.py`, `hooks.py`, `harness.py`, `diffs.py`, `op_guard.py`, `doctor.py`: stdlib IPC, process-tree cleanup, import overlays, unified-diff resolution, and preflight diagnostics.

## Tests

```sh
python3 -W error::ResourceWarning -m unittest discover -s rsipod -t . -v   # from core (CPU)
```
