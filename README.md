<p align="center">
  <img alt="RSIPod" src="assets/rsipod-logo.svg" width="360">
</p>

<h3 align="center">Live Hot-Reload Runtime for Production ML Engines</h3>

<p align="center"><b>Keeping Weights Warm While Iterating on Production ML Engines</b></p>

<p align="center">
  <a href="#quick-start"><img alt="Quick Start" src="https://img.shields.io/badge/Quick%20Start-Guide-0f766e.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-3776ab.svg"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache%202.0-green.svg"></a>
</p>

<p align="center">
  <a href="#who-should-use-rsipod"><b>Who Should Use RSIPod</b></a> ·
  <a href="#how-it-works"><b>How It Works</b></a> ·
  <a href="#supported-engines--results"><b>Engines &amp; Results</b></a> ·
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#next-steps--road-map"><b>Roadmap &amp; Docs</b></a> ·
  <a href="https://github.com/hao-ai-lab"><b>Hao AI Lab</b></a>
</p>


RSIPod is an in-process live hot-reload runtime for ML engines.
Today, testing even a one-line change in a production ML engine requires minutes of cold restart to reload model weights, recompile kernels, and recapture CUDA graphs.
RSIPod eliminates this reload overhead while keeping live GPU state safe and reversible.
It hot-swaps Python functions, Triton/C++/CUDA kernels, and CUDA graphs directly inside a warm engine, with live execution checks (`witness`), instant journaled rollback, and warm crash recovery in seconds.
On vLLM, this cuts edit turnaround from 228 s down to as low as ~100 ms across most of the codebase.

RSIPod works out of the box with existing serving engines (`vLLM`, `SGLang`) as a pure-stdlib Python library plus thin per-engine adapters—no intrusive upstream source changes required.


## Quick Start

Requires Python 3.11+ (CPU toy engine needs zero dependencies; real GPU runs need `vllm` or `sglang`):

```bash
git clone https://github.com/hao-ai-lab/rsipod.git && cd rsipod
pip install -e .
```

**1. Verify your environment and run the CPU reference suite (no GPU required):**

```bash
rsipod doctor
rsipod list
rsipod conformance toy
```

**2. Hot-reload, verify, and roll back directly in Python:**

```python
from kernel.toy_lab import ToyLab

lab = ToyLab()
try:
    base = lab.check()
    patch = lab.patches()["visible"]
    assert lab.install(patch)["outcome"] == "committed"
    edited = lab.check()          # verifies output + per-rank witness execution
    assert edited["proven"] is True
    assert lab.uninstall()["state"] == "base"  # instant journaled rollback
finally:
    lab.close()
```

For real-GPU `vLLM` and `SGLang` walkthroughs, see [`docs/quickstart.md`](docs/quickstart.md) and [`repos/vllm/examples/live-edit-qwen3/README.md`](repos/vllm/examples/live-edit-qwen3/README.md).


## Update
- [2026/11/27] Released RSIPod v0.0.2 🎉
- [2026/11/24] Integrated [NVIDIA Dynamo Snapshot](https://github.com/ai-dynamo/snapshot) for fast warm recovery via `cuda-checkpoint`
- [2026/11/16] Added SGLang live-editable adapter.
- [2026/11/10] Open-sourced RSIPod v0.0.1 🎉
- [2026/11/06] Added vLLM live hot-reload kernel and adapter.


## Who Should Use RSIPod?

- **Engineers iterating on production ML engines:** If you repeatedly test scheduling, model, or kernel edits in a real system, RSIPod replaces multi-minute restarts with selective live updates (Python, Triton, CUDA graphs, and C++/CUDA) in milliseconds to seconds, with live execution checks so stale graphs or silent no-ops never mislead benchmarks.
- **Automated optimization loops on GPU engines:** RSIPod exposes a small, uniform Python interface (`install`, `check`, `reset`, `uninstall`, `status`) so edit-and-verify loops can roll back or warm-recover cleanly after bad edits.
- **Infra teams running production forks:** Real production engines carry years of custom logic and continuous upstream merges. RSIPod attaches non-intrusively via thin per-engine adapters under `repos/<engine>/`.


## How It Works

- **Keep GPU weights and states warm while swapping only what changed:** RSIPod applies each edit at the lowest safe tier — runtime flags, Python functions, `@triton.jit` kernels, selective CUDA graphs, or `.cu` side-libraries — with a pre-warmed fork server and NVIDIA Dynamo GMS & Snapshot fallback when an edit crosses a process boundary or crashes a worker.
- **Atomic commit with live execution checks and rollback:** Edits stage while the engine runs, commit atomically across all GPU ranks between steps, record per-rank call counts (`witness`) to prove the new code executed, and reverse via journaling (`~0.05 s` undo).
- **Adapter verification suite:** Every adapter is validated against the conformance test suite (`rsipod conformance`, [`core/conformance/README.md`](core/conformance/README.md)).

Explore the interactive map in [`docs/architecture.html`](docs/architecture.html) or read the layer breakdown in [`docs/concepts.md`](docs/concepts.md):

```text
+---------------------------------------------------------------------------------------------------+
| Layer 1 · Runtime Library & CLI       core/rsipod/                                                |
|   BaseLab · RecaptureCoordinator · graph_kernels (Tier A) · shared state services (S1-S5) · CLI   |
+---------------------------------------------------------------------------------------------------+
| Layer 2 · Hot-Reload Kernel (stdlib)  core/kernel/                                                |
|   Coordinator & Session (2PC) · swap & jit (R0 / Triton) · witness & Journal · findings/identity  |
+---------------------------------------------------------------------------------------------------+
| Layer 3 · Warm Recovery & Substrate   core/rsipod/warm/, core/forksafe.py                         |
|   forksafe & IPC · Zygote + CUDA IPC Holder · Dynamo GMS Standby Shadow & CRIU Snapshot           |
+---------------------------------------------------------------------------------------------------+
| Layer 4 · Thin Engine Adapters        repos/<engine>/ (2 engines)                                 |
|   vLLM · SGLang                                                                                   |
+===================================================================================================+
| Cross-Cutting Plane · core/conformance/ & core/kernel/formal/                                     |
|   Adapter Conformance Suite (c0-c10) · Kernel Protocol TLA+ Specs                                 |
+---------------------------------------------------------------------------------------------------+
```

### Hot-Reload & Recovery Mechanism

RSIPod routes each edit to the cheapest safe tier and falls back to warm recovery only when an edit crosses a process boundary or faults. Example latencies measured on vLLM:

| Hot-Reload / Recovery Tier | What Changes | Typical Latency |
| :--- | :--- | ---: |
| **Live runtime config** | Scheduler & batching flags (`max_num_seqs`, policy) in process | 5 ~ 20 ms |
| **Python & Triton hot-swap** | Python functions & `@triton.jit` kernels across all ranks (~0.05 s undo) | 50 ~ 200 ms |
| **Selective CUDA graph recapture** | Only CUDA graphs affected by an edited forward path | 0.5 ~ 5 s |
| **C++/CUDA (`.cu`) side-library reload** | Compiled native kernels rebound into `torch.ops._C` + selective recapture | 5 ~ 20 s [^1] |
| **Standby Shadow / Snapshot** | Parked GPU-weight-resident failover or NVIDIA Dynamo GMS / CRIU / `cuda-checkpoint` restore | 100 ms ~ 7 s |

[^1]: depending on kernel compilation time and the structure of shared library


### Safety & Correctness Guarantees

Every live edit is guarded against silent no-ops, stale CUDA graphs, and state drift:

| Guarantee | What It Enforces |
| :--- | :--- |
| **[Atomic step-gap swap](docs/mechanisms.md)** | Stages edits while the engine runs and commits across all ranks together between steps. |
| **[Execution check](core/INTERFACE.md)** | Counts calls on every rank so silent no-op edits (`zero_witness`) fail instead of passing. |
| **[Journaled rollback](docs/mechanisms.md)** | Logs every mutation's inverse; `uninstall` restores exact code objects and verifies base identity. |
| **[Explicit restart boundaries](docs/kernels-and-graphs.md)** | Refuses unsafe edits before touching state and names the cheapest warm tier (Triton, CUDA graph recapture, `.cu` reload, or pre-warmed fork server + CUDA IPC). |
| **[Adapter conformance suite](core/conformance/README.md)** | Verifies repeatability, parity with fresh restart, crash/hang fault handling, and repeated undo stability. |

See [`docs/mechanisms.md`](docs/mechanisms.md) for all restart boundaries and CPU tests.


## Supported Engines & Results

| Engine | Category | Supported Hot-Reload | Restart | `RSIPod` | Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **`vLLM`** | Serving | Python, Triton, selective CUDA graphs, `.cu`, live reconfig, Dynamo GMS/Snapshot & Shadow | 228 s | 0.08 ~ 2.4 s | **up to 95×** |
| **`SGLang`** | Serving | Python, Triton, CUDA graphs, warm fork server, CUDA IPC, Dynamo GMS/Snapshot & Shadow | 66.4 s | 0.38 ~ 1.77 s | **up to 176×** |

See **[`docs/concepts.md`](docs/concepts.md)** for core concepts, **[`docs/mechanisms.md`](docs/mechanisms.md)** for restart boundaries and Dynamo benchmarks, and **[`docs/engines.md`](docs/engines.md)** for full engine tables and per-tier costs.


## Documentation Map
- **[`docs/quickstart.md`](docs/quickstart.md)** — 30-second CPU and real-GPU Python library walkthroughs.
- **[`docs/concepts.md`](docs/concepts.md)** — Plain-English overview of `rsipod`, hot-reload tiers, live execution checks (`witness`), and journaled rollback.
- **[`docs/engines.md`](docs/engines.md)** — Supported engine summary, measured speedups, and repository layout.
- **[`docs/mechanisms.md`](docs/mechanisms.md)** — Restart-boundary table, NVIDIA Dynamo GMS & Snapshot alignment benchmarks, and CPU tests.
- **[`docs/kernels-and-graphs.md`](docs/kernels-and-graphs.md)** — Deep dive into Python bytecode swaps, Triton `@jit` rebuilds, and CUDA graph replay / `Tier-A` patching.
- **[`docs/services.md`](docs/services.md)** — Shared single-engine state services (`S1`–`S5`: memory, zygote, compile cache, auxiliary stages, buffers).
- **[`core/conformance/README.md`](core/conformance/README.md)** — Adapter conformance suite (`rsipod conformance`) and CPU toy lab guide.
- **[`CONTRIBUTING.md`](CONTRIBUTING.md)** & **[`.agents/plugins/rstack/README.md`](.agents/plugins/rstack/README.md)** — Contributor guidelines and repository CI gates.

## Next Steps & Road map

- 🚧 Zero-recapture CUDA graph patching: Generalizing in-place kernel parameter updates inside live CUDA graphs without recapture.
- 🚧 Broader single-engine hot-reload coverage: Expanding live-edit support for distributed training, video generation, and RL engine adapters.

🚧 = in progress


## Contributors

<p>
  <a href="https://github.com/GindaChen"><img src="https://github.com/GindaChen.png?size=112" width="56" alt="Junda Chen" title="Junda Chen (@GindaChen)"></a>
</p>

## Citation

```bibtex
@misc{rsipod2026,
  title        = {{RSIPod}: A Live Hot-Reload Runtime for {RSI} on {AI} Infrastructure},
  author       = {{Hao AI Lab}},
  year         = {2026},
  howpublished = {\url{https://github.com/hao-ai-lab/rsipod}}
}
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
