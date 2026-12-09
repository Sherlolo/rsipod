# SGLang live-engine adapter

Owns the five live-engine verbs (`install`, `check`, `reset`, `uninstall`, `status`) on a running
`sglang.Engine` (and on the CPU `toysgl` fixture).

## Contract and invariants

- **Lockstep TP step-gap quiescence (`lab.py`, `agent.py`):** `SglangLab.at_gap` sends an
  `RpcReqInput("rsipod_gap")` on `engine.send_to_rpc`. TP rank 0 receives it in
  `Scheduler.recv_requests` and broadcasts it over `tp_cpu_group` to every TP rank in the same
  scheduler iteration, before `get_next_batch_to_run`. Each rank drains any pending overlap
  `result_queue` via `pause_generation(mode="retract")` + `continue_generation`, parks on its
  main loop thread while Phase 2 runs over per-rank `AF_UNIX` control connections, and exits
  through `handle_rpc_request`'s collective barrier.
- **Selective CUDA-graph recapture (`recapture.py`):** Edits to `GRAPH`-reachable modules
  (`*.srt.models.*` and `*.srt.layers.*`, excluding eager `sampler` and `logits_processor`)
  automatically run `R1 recapture` across all TP ranks concurrently in the commit gap under
  `witness.capture()`. It recaptures both graph phases: decode graphs per batch size
  (`capture_bs` / `max_bs`) and, when `--cuda-graph-backend-prefill` is not `disabled`, prefill
  graphs per token count (`capture_num_tokens` / `max_num_tokens`). The patch picks what to
  recapture with `r1: {"sizes": [...], "prefill_sizes": [...], "modes": ["decode", "prefill"]}`;
  unchosen sizes and phases are dropped, so they run eagerly on the new code until
  `recapture_extend(txn, sizes, prefill_sizes)`. If recapture or `recapture_extend` fails on
  any single TP rank, every rank rolls back in the same gap (`rebuild_failed`), restoring the
  prior graphs without re-capturing.
- **Tier A pointer swap (`tier_a.py`):** a Triton-only edit of graph code first tries to patch
  the kernel nodes of every captured decode graph and prefill segment in place
  (`rsipod.graph_kernels`): recompile, check the launch ABI, switch the `CUfunction` in exec
  and template, undo in the journal. Anything it cannot patch safely (no template because
  `keep_graph` was off, dedup-shared execs, an ABI change, a node of an unknown type) falls back
  to R1 recapture with nothing changed, and the reply carries `tier_a_fallback`. The agent turns
  `keep_graph` on in each scheduler process before the first capture.
- **Respawn that keeps edits (`lab.py`):** `reset("respawn", keep="all" | <txn id>)` restarts the
  engine, then installs the kept edits again, oldest first and under their old ids (so
  `uninstall(<id>)` still works), and stops at the first that fails. The reply lists `replayed`,
  `dropped` and `replay_s`. An unknown id (`unknown_txn`) or `keep` with `kind="state"` is
  refused before anything restarts.
- **Deterministic `reset("state")` (`agent.py`):** Drains overlap state, asserts
  `scheduler.flush_cache() is True` (clearing `RadixCache`, `req_to_token_pool`, and
  `token_to_kv_pool_allocator`), zeroes hybrid Mamba/GDN recurrent state buffers (guarding
  upstream issue #50139), and resets `random` and `torch` RNG seeds to `random_seed=0`. Both
  `install` (post-commit) and `uninstall` (`R3` undo reset) flush cached KV/recurrent state in
  the step gap so subsequent checks never read pre-edit or post-edit prefix cache entries.
- **Dynamo GMS + non-pauseable decode CUDA graphs (`lab.py`, `agent.py`, `snapshot_hooks.py`):**
  Passing `allow_nonpauseable_cuda_graphs=True` on a Dynamo GMS `SglangLab` enables decode CUDA
  graphs (`cuda_graph_backend_decode="full"`, `cuda_graph_backend_prefill="disabled"` by default)
  by delegating `GMSMemorySaverImpl.cuda_graph` to standard `torch.cuda.graph` in both parent and
  spawned scheduler workers. It fails closed whenever any caller attempts `pause("cuda_graph")` or
  passes `"cuda_graph"` in `SglangQuiesceHooks(release_tags=...)`, keeping CRIU + `cuda-checkpoint`
  snapshot quiesce strictly scoped to `("weights", "kv_cache")`.
- **Zero-copy Dynamo GMS RO meta-loader shim (`agent.py`, `lab.py`):**
  For all Dynamo GMS `SglangLab` runs (independent of `allow_nonpauseable_cuda_graphs`),
  `sync_sglang_gms_globals` patches `GMSModelLoader._create_meta_model` so RO workers build their
  module skeleton directly under `torch.device("meta")` via `_initialize_model` instead of
  SGLang's `DummyModelLoader` (which re-enters `torch.device("cuda")` and leaks a full duplicate
  weight copy into PyTorch's caching allocator). Teardown (`_restore_weight_cache_env`) restores
  the original `_create_meta_model`.
- **Single-node DP with TP:** RSIPod registers `dp_size * tp_size` schedulers for
  replicated DP. Attention DP uses the existing TP world and requires global control
  broadcast. The coordinator waits for every registered rank to acknowledge the
  same gap and report idle before it applies or rolls back a patch. The tokenizer
  control path delivers the request through the DP controller.
- **Decode-only smoke tests:** use `--disaggregation-mode decode --disaggregation-transfer-backend fake`.
  The check supplies fake bootstrap rooms for the generation requests. Use this path
  for decode and transaction coverage. Numerical comparisons belong to normal generation.
- **SglangLab scope:** single-node PP1 with fixed membership. The lab rejects real
  PD transfers. Use the same DP and TP topology for the entire lab session.

## Multi-node Attention DP launcher

Run one launcher per node and provide the same private, newly created
shared control directory in `RSIPOD_HCU_RUN_DIR` on every node. Put
`repos/sglang` on `PYTHONPATH` alongside your SGLang installation and pass
the same SGLang server arguments you use for the deployment, with each
node's own `--node-rank`. The HCU command uses the following entry point.

    python3 -m adapter.multirank_launch --rsipod-hcu <SGLang server arguments>

The multi-node HTTP entry point supports fixed PP1 and Attention DP with
global control, and decode-only fake transfer. The TP world must divide
evenly across nodes and Attention DP groups. For example, TP32/DP4 on eight
nodes and TP40/DP5 on ten nodes each assign four scheduler ranks per node.
Use one tokenizer worker. The HCU flag runs the plugin's AITER bootstrap
and leaves Tier A graph-template setup disabled, as needed by the HCU
recapture path.

Rank zero publishes the global gap endpoint in the shared directory. Each
launcher validates its local workers before publishing the rank receipts
and request directories used by the transaction controller. Point the transaction controller to the case that owns this `participants`
directory.
Patch payloads, topology manifests, and model launch arguments belong to
the deployment.

The following CPU check uses real local worker sockets and the shared
directory transport. It verifies the production rank placement rules
and checks that each worker answers a request through its published
control directory.

    python3 -B -m unittest discover -s repos/sglang/adapter -t repos/sglang -p test_multirank_launch.py
