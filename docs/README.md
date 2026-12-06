# Docs

Docs about how this repo and its shared runtime work. Nothing engine-specific lives here: an engine's
architecture goes in `repos/<engine>/docs/`, its measurements in `repos/<engine>/kb/`.

```
docs/
  README.md                       this index
  quickstart.md                   30-second CPU and real-GPU live hot-reload walkthroughs
  architecture.html               offline interactive architecture map and sequence walkthroughs
  concepts.md                     plain-English overview of rsipod, hot-reload layers, witness, and rollback
  engines.md                      supported ML engines, conformance status, and repository layout
  mechanisms.md                   restart boundaries, Dynamo GMS + Snapshot benchmarks, and CPU tests
  services.md                     shared state services (S1-S5)
  lessons.md                      framework lessons from building live-editable engine adapters
  kernels-and-graphs.md           bytecode swap, Triton @jit rebuild, CUDA graphs, execution checks, and warm-cache restart taxes
  process/
    local_and_self_hosted_ci.md   self-hosted runner routing (RSIPOD_CI_RUNNER) and local commit-status CI
```

Rules:

- Make a folder only when its first doc arrives. No empty placeholders.
- Docs describe how things are now. Update them in place; no decision logs or changelogs.
- Add every new doc to the index below.

## Index

- [Quick Start](quickstart.md): copy-pasteable 30-second CPU (`ToyLab` / `ToySglangLab`) and real-GPU (`vllm`) library walkthroughs covering `install`, `check`, `reset`, and `uninstall`.
- [Interactive architecture explorer](architecture.html): offline single-file widget mapping the runtime layers, component ownership and boundaries, and sequence walkthroughs.
- [RSIPod concepts](concepts.md): plain-English overview of `rsipod` vs. `core/`, hot-reload layers, execution proof (`witness`), journaled rollback, restart boundaries, and the adapter conformance suite.
- [Supported engines & benchmarks](engines.md): summary table across supported ML engines, headline speedups, and repository layout.
- [Restart boundaries, interface & tests](mechanisms.md): full restart-boundary table, NVIDIA Dynamo GMS & Snapshot integration benchmarks, and CPU test commands.
- [Shared state services (`rsipod.services`)](services.md): unified S1 GPU memory (`MemoryService`), S2 shared zygote (`ZygoteService`), S3 compile/graph cache (`CompileCacheService`), S4 shared auxiliary (`AuxiliaryModelService`), and S5 indexed prefetch & versioned replay buffers (`IndexedPrefetchService`, `VersionedReplayBufferService`) composed beneath `core/kernel/`.
- [Lessons from building live-editable engines](lessons.md): framework lessons and rules for applying them.
- [Bytecode swap, kernel rebuild, and CUDA graph replay](kernels-and-graphs.md): why Python bytecode swaps stop at `@triton.jit` and `CUDAGraph` boundaries, how `core/kernel/jit.py` rebuilds kernels in place with zero-recompile undo, how the two-ledger execution check (`live` vs. `capture`) prevents false positives, what selective graph recapture does today in the vLLM adapter, the target design for lazy recapture and in-place CUDA graph node updates (`cuGraphExecKernelNodeSetParams`, `cuGraphExecUpdate`), and how warm-cache restart taxes break down across engines.
- [Local and self-hosted CI](process/local_and_self_hosted_ci.md): how `.github/workflows/cpu-tests.yml` and `.github/workflows/pr-rules.yml` route between a self-hosted runner (`vars.RSIPOD_CI_RUNNER`) and `ubuntu-latest`, how persistent runner workspaces stay CPU-isolated and idempotent, and how local commit-status CI (`statuses/<sha>`) keeps pull requests verified when GitHub Actions dispatch is paused.
