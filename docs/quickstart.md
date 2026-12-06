# Quick Start

Run `rsipod` locally in Python to hot-reload a function between steps, verify live execution (`witness`), and roll back cleanly. Requires Python 3.11+.

## Install

```bash
git clone https://github.com/hao-ai-lab/rsipod.git && cd rsipod
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
```

*(Without installing the package, prefix commands with `PYTHONPATH=core python3 -m rsipod`.)*

---

## Option A: No GPU (30 seconds)

Run preflight diagnostics and the CPU conformance suite, then hot-reload the 2-rank stdlib `ToyLab` directly in Python:

```bash
# 1. Verify core runtime and discovered engine adapters (no GPUs required)
rsipod doctor
rsipod list
rsipod conformance toy
```

```python
from kernel.toy_lab import ToyLab

lab = ToyLab()
try:
    base = lab.check()
    patch = lab.patches()["visible"]
    reply = lab.install(patch)
    assert reply["outcome"] == "committed", reply

    edited = lab.check()
    assert edited["proven"] is True
    assert edited["output"] != base["output"]

    undone = lab.uninstall()
    assert undone["state"] == "base"
finally:
    lab.close()
```

---

## Option B: Real GPU (vLLM example)

With `vllm` installed in the active Python environment and a GPU assigned (`CUDA_VISIBLE_DEVICES=0`):

```bash
# Inspect real-engine conformance flags and run the vLLM live-edit walkthrough
rsipod conformance vllm --real -- --help
```

Or drive `VllmLab` directly from Python (see [`repos/vllm/examples/live-edit-qwen3/README.md`](../repos/vllm/examples/live-edit-qwen3/README.md) for a complete runnable script):

```python
import sys
sys.path.insert(0, "core")
sys.path.insert(0, "repos/vllm")

from adapter.conformance_lab import VllmLab

lab = VllmLab()
try:
    base = lab.check()
    # Build a {"files": {"vllm.v1.worker.gpu.sample.sampler": new_source}} patch
    reply = lab.install({"files": {"vllm.v1.worker.gpu.sample.sampler": new_source}})
    assert reply["outcome"] == "committed", reply
    checked = lab.check()         # output, proven, witness, cost_s
    lab.uninstall()               # instant journaled rollback to base
finally:
    lab.close()
```

---

## What Just Happened?

1. **`lab.install(patch)`:** Parsed the replacement module text and staged the swap while the engine ran. In a brief step gap, every worker rank verified the base matched and swapped the modified code object atomically (`R0 swap`), or refused fail-closed if the edit touched a restart boundary.
2. **`lab.check()`:** Ran the workload and returned `"proven": True` along with per-rank `"witness"` call counts proving the edited function actually executed on every rank.
3. **`lab.uninstall()`:** Replayed the inverse mutation journal in reverse order—restoring the exact original code objects without restarting.

## Next Steps

- **[`docs/concepts.md`](concepts.md)** — Hot-reload layers, live execution checks (`witness`), journaled rollback, and restart boundaries.
- **[`docs/engines.md`](engines.md)** — Supported ML engines, measured speedups, and repository layout.
- **[`docs/mechanisms.md`](mechanisms.md)** — Restart-boundary table and NVIDIA Dynamo GMS & Snapshot integration benchmarks.
