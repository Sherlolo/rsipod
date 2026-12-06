# RSIPod Shared Services (`rsipod.services`)

`core/rsipod/services/` houses pure-stdlib, engine-agnostic state services that sit beneath [`core/kernel/`](../core/INTERFACE.md) and compose across supported engines (`vLLM`, `SGLang`).

Instead of each `repos/<engine>/services/` adapter reinventing weight residency, fork servers, or artifact caches, shared services standardize ownership, lease fencing, and staleness-stamp contracts while keeping `core/` free of engine or torch imports.

## Architecture Layering

```text
core/kernel/          (two-phase txns, code swap, JIT rebuild, witness, journal)
        │
        ▼
core/rsipod/services/ (S1 Memory · S2 Zygote · S3 Cache · S4 Aux · S5 Buffers)
        │
        ▼
core/rsipod/warm/     (WeightStore, DynamoGmsStore, QuiesceHooks, RecoveryDriver, stamp_diff)
        │
        ▼
repos/<engine>/       (engine adapters implementing the 5-verb INTERFACE.md contract)
```

## Service Map (`S1`–`S5`)

| Service | Scope | Status | Primary Contract & Mechanism |
|---|---|---|---|
| **S1 Memory** | Unified GPU memory & state ownership (`ro_weights`, `kv_pool`, `cow_s0_snapshot`, `ro_aux_weights`, `actor_rollout_shared`) | **Shipped** ([`memory.py`](../core/rsipod/services/memory.py)) | `MemoryService`, `MemoryHandle`, `SnapshotLease`; `WeightStore` / Dynamo GMS / CUDA IPC + `stamp_diff` |
| **S2 Zygote** | Pre-imported Python/CUDA fork server | **Shipped** ([`zygote.py`](../core/rsipod/services/zygote.py)) | `ZygoteService`, `ZygoteProfile`, `SpawnedChild`, `profile_for_engine`; `forksafe` guards + `AF_UNIX` `SCM_RIGHTS` |
| **S3 Cache** | Triton, Inductor, FlashInfer & CUDA-graph artifact store | **Shipped** ([`cache.py`](../core/rsipod/services/cache.py)) | `CompileCacheService`, `EnvFingerprint`, `CacheEntry`; per-entry `flock` + atomic `os.replace` + SHA-256 verification |
| **S4 Auxiliary** | Shared frozen VAE, text encoder, reward, reference, and judge stage helpers | **Shipped** ([`auxiliary.py`](../core/rsipod/services/auxiliary.py)) | `AuxiliaryModelService`, `AuxStageKind`, `AuxStageSpec`, `AuxInvocationReceipt`; S1 `ro_aux_weights` RO leases + LRU cache |
| **S5 Buffers** | Indexed mmap prefetch & `code_version`-fenced RL replay buffers | **Shipped** ([`buffers.py`](../core/rsipod/services/buffers.py)) | `IndexedPrefetchService`, `VersionedReplayBufferService`, `PrefetchItem`, `VersionedEntry`, `BufferResetReceipt` |

## S1: Unified GPU Memory & State Service (Shipped)

[`core/rsipod/services/memory.py`](../core/rsipod/services/memory.py) unifies three engine-family memory lifecycles behind `MemoryService`:

1. **Inference RO & KV pools (`ro_weights`, `kv_pool`):** Attaches pluggable [`WeightStore`](../core/rsipod/warm/weight_store.py) backends (`DiskStore`, NVIDIA Dynamo GMS VMM, or CUDA IPC caches) via `attach_store()` or registers explicit regions via `register_region()`. Read-only pools refuse `read_only=False` and `writable=True` leases fail-closed, and every stamp is validated with [`stamp_diff`](../core/rsipod/warm/types.py) so stale loaders or drifted checkpoints never attach silently.
2. **Training baseline snapshots (`cow_s0_snapshot`):** Coordinates single-writer / multi-reader `SnapshotLease` locks over `S0` baseline keys (`weights`, `adam_m`, `adam_v`, `rng`). `restore_s0()` verifies an active writable lease, checks the expected epoch and stamp, and increments the epoch monotonically so stale retries fail closed.
3. **RL auxiliary & Actor↔Rollout handoff (`ro_aux_weights`, `actor_rollout_shared`):** Protects reference/reward weights as read-only (`ro_aux_weights`) and transfers handles across roles with `share_handle()` while preserving the `stamp` and `incarnation` fence (and blocking handoff while an exclusive writer lease is active).

### Safety & Ownership Invariants

- **Single-writer / multi-reader locking:** Multiple readers share `ro_weights`, `ro_aux_weights`, and `cow_s0_snapshot` concurrently; writers require exclusive access (zero active readers and zero active writers), and `ro_weights` / `ro_aux_weights` reject writable leases unconditionally.
- **Stamp staleness guard:** Every `register_region()`, `attach_store()`, `acquire_lease(..., expected_stamp=...)`, and `restore_s0(..., expected_stamp=...)` validates stamps via `stamp_diff()` across `files`, `weights`, `env`, and `extra`, failing closed on any drift.
- **Incarnation fence on role handoff:** `share_handle()` blocks while an exclusive writer lease is active and preserves both `stamp` and `incarnation` (or bumps `incarnation` explicitly on epoch promotion) across `actor` ↔ `rollout` transitions.
- **Orphan lease cleanup:** When a participant dies, `holder_died(holder_id)` releases all leases held by that worker, decrements handle refcounts idempotently, and clears stale writer locks.
- **Owner-scoped teardown:** `teardown()` calls `store.stop()` only on `WeightStore` instances registered with `own_store=True`; foreign stores and shared external handles (`own_store=False`) are never stopped.

### Public API Summary (`rsipod.services.memory`)

| Symbol | Purpose |
|---|---|
| `MemoryPoolKind` | Enum of pool kinds (`ro_weights`, `kv_pool`, `cow_s0_snapshot`, `ro_aux_weights`, `actor_rollout_shared`) |
| `MemoryHandle` | Frozen descriptor (`handle_id`, `pool_kind`, `engine`, `role`, `gpus`, `size_bytes`, `stamp`, `ipc_token`, `gms_handle`, `read_only`, `incarnation`, `refcount`) |
| `SnapshotLease` | Frozen reader/writer lease (`lease_id`, `handle_id`, `holder_id`, `epoch`, `writable`, `epoch_state_keys`) |
| `MemoryService` | Thread-safe coordinator (`attach_store`, `register_region`, `acquire_lease`, `restore_s0`, `release_lease`, `holder_died`, `share_handle`, `probe_all`, `teardown`) |

## S2: Shared Zygote & Pre-Fork Service (Shipped)

[`core/rsipod/services/zygote.py`](../core/rsipod/services/zygote.py) standardizes the warm pre-fork daemon on top of [`core/forksafe.py`](../core/forksafe.py):

- **Fail-closed poison & guard arming:** `arm_guards()` checks `forksafe.fork_poisoned()` and `forksafe.poison_reasons()` before calling `forksafe.install_all_guards(...)`, optional module preloading, and `forksafe.freeze_gc_before_fork()`.
- **`AF_UNIX` + `SCM_RIGHTS` fork protocol:** `spawn_child()` passes file descriptors via `socket.send_fds` / `socket.recv_fds`, forks the worker, runs `forksafe.unpatch_child()` + `forksafe.apply_child_runtime_affinity()`, invokes the worker handler, and tracks/reaps PIDs with zero leaked sockets or zombies.

### Public API Summary (`rsipod.services.zygote`)

| Symbol | Purpose |
|---|---|
| `ZygoteProfile` | Frozen engine profile (`engine`, `preload_modules`, `env_defaults`, guard/GC flags) |
| `profile_for_engine` | Resolves an engine name or alias to its `ZygoteProfile` |
| `SpawnedChild` | Frozen child metadata (`pid`, `role`, `engine`, `incarnation`, `child_guard_report`, `affinity_report`) |
| `ZygoteService` | Thread-safe context-managed coordinator (`arm_guards`, `start`, `spawn_child`, `wait_child`, `reap_finished`, `status`, `teardown`, `close`) |

## S3: Shared Compile & Graph Cache Service (Shipped)

[`core/rsipod/services/cache.py`](../core/rsipod/services/cache.py) provides a fail-closed, cross-process artifact cache behind `CompileCacheService`:

- **Environment fingerprint binding:** `EnvFingerprint` hashes `gpu_arch`, `cuda_version`, `triton_version`, `torch_version`, `driver_version`, `engine`, and `extra` into a canonical SHA-256 `digest()`. Mismatches raise `FingerprintMismatchError` under `strict=True` or treat the entry as a cache miss (`None`) under `strict=False`.
- **Per-entry `flock` + atomic replace:** `put()` writes payload and sidecar JSON manifest to temporary files and publishes them via `os.replace` under an exclusive per-entry `fcntl.flock`; `get()` verifies manifest integrity, payload length, and SHA-256 checksum under a shared `flock`, raising `CacheCorruptError` (`strict=True`) or evicting (`strict=False`) on tampering.

### Public API Summary (`rsipod.services.cache`)

| Symbol | Purpose |
|---|---|
| `CacheArtifactKind` | Artifact category enum (`triton_kernel`, `torch_inductor`, `flashinfer`, `cuda_graph_plan`, `custom`) |
| `EnvFingerprint` | Frozen GPU/CUDA/Triton/Torch ABI fingerprint with `to_dict()`, `from_dict()`, and `digest()` |
| `CacheEntry` | Frozen entry descriptor (`namespace`, `key`, `kind`, `fingerprint_digest`, `payload_path`, `size_bytes`, `sha256`, `created_at`, `metadata`) |
| `CompileCacheService` | Thread-safe, context-managed disk cache (`put`, `get`, `invalidate`, `list_entries`, `stats`, `teardown`, `close`) |

## S4: Shared Auxiliary & Frozen Stage Helper (Shipped)

[`core/rsipod/services/auxiliary.py`](../core/rsipod/services/auxiliary.py) manages non-updated auxiliary models (`vae`, `text_encoder`, `reward_model`, `reference_model`, `judge`, `custom`) behind `AuxiliaryModelService`:

- **Read-only S1 weight fencing:** `register_stage()` rejects writable handles and non-RO pools fail-closed (`read_only=True` in `ro_aux_weights` or `ro_weights`), while `invoke()` acquires a per-call RO `SnapshotLease` with `expected_stamp` validation and releases it in `finally:` even when `infer_fn` raises.
- **Lock-free inference & bounded LRU caching:** Internal locks are released across blocking `infer_fn(payload, context)` calls, results are cached per `(stage_id, version, input_digest)` in a bounded `OrderedDict` LRU cache, and `bump_version()` / `unregister_stage()` atomically invalidate cached entries and run stage `close_fn()` hooks outside locks.

### Public API Summary (`rsipod.services.auxiliary`)

| Symbol | Purpose |
|---|---|
| `AuxStageKind` | Enum of frozen stage categories (`vae`, `text_encoder`, `reward_model`, `reference_model`, `judge`, `custom`) |
| `AuxStageSpec` | Frozen stage descriptor (`stage_id`, `kind`, `engine`, `model_id`, `version`, `handle_id`, `gpus`, `max_cache_entries`) |
| `AuxInvocationReceipt` | Frozen invocation receipt (`stage_id`, `version`, `caller_id`, `input_digest`, `cache_hit`, `cost_s`, `lease_id`, `output`) |
| `AuxiliaryModelService` | Thread-safe context-managed stage helper (`register_stage`, `invoke`, `bump_version`, `unregister_stage`, `list_stages`, `get_stage`, `stats`, `teardown`, `close`) |

## S5: Indexed Prefetch & Versioned RL Replay Buffers (Shipped)

[`core/rsipod/services/buffers.py`](../core/rsipod/services/buffers.py) provides two thread-safe, context-managed buffer services with zero leaked file descriptors or `mmap` handles:

- **Indexed dataset prefetch (`IndexedPrefetchService`):** Builds atomic headered binary offset + SHA-256-prefix indexes (`RSIIDX01`), maps non-empty datasets read-only via `mmap.ACCESS_READ` (supporting empty 0-record files cleanly), verifies slice lengths/checksums fail-closed (`IndexCorruptError`), and checkpoints/restores sequential cursors atomically.
- **Versioned RL replay (`VersionedReplayBufferService`):** Bounded `deque` rollout buffer tagging every entry with `code_version`, filtering `sample()` to the active version unless `allow_stale=True`, enforcing `reject_stale_push` / `drain_on_version_mismatch`, and returning `BufferResetReceipt` on `advance_code_version()` and `reset_state()`.

### Public API Summary (`rsipod.services.buffers`)

| Symbol | Purpose |
|---|---|
| `PrefetchItem` | Frozen dataset record (`index`, `offset`, `length`, `payload`) |
| `VersionedEntry` | Frozen rollout entry (`seq`, `code_version`, `payload`, `metadata`) |
| `BufferResetReceipt` | Frozen reset/promotion receipt (`drained`, `retained`, `active_code_version`, `epoch`) |
| `IndexedPrefetchService` | Thread-safe mmap reader (`build_index`, `open`, `get`, `seek`, `next_batch`, `checkpoint_cursor`, `restore_cursor`, `close`) |
| `VersionedReplayBufferService` | Thread-safe versioned replay buffer (`push`, `sample`, `advance_code_version`, `reset_state`, `stats`, `close`) |

## Real B200 Hardware Verification (`S1`–`S5` + Dynamo GMS `0.9.0`)

Measured on `NVIDIA B200` (`gemma-3-1b-it`, PyTorch `2.14.0+cu130`, Triton `3.8.0`, Transformers `5.20.2`, vLLM `0.33.0`): real `Dynamo GMS 0.9.0` (`bfloat16`, `1× B200`) verified cross-process RO fencing with `0` handshake errors and `0 MiB` `bump_version` delta.

| Service / Suite | Shapes Tested | Cold / Warm | Verified Invariants & Measurements |
|---|---|---:|---|
| **S1 `MemoryService`** (`2× B200`) | `1024x1024_bf16`, `2048x4096_bf16` | `0.712 s` alloc / `2.689 s` IPC (`4.149 s` total) | Cross-GPU SHA/sum exact; RO write/RW-share blocked; `holder_died` cleared `1` orphan; `stamp_diff` mutation fail-closed |
| **S1 + S4 (`Dynamo GMS 0.9.0`, `1× B200`)** | `short_9in_16out`, `long_33in_24out` | `1.328 s` cold / `76 µs` LRU hit (`0.367 s` GPU warm replay) | `2,059,403,264 B` (`97` allocs); RO writable & RW connect refused; `0` handshake errors; `2,862 -> 2,862 MiB` (`0 MiB` on `v2` bump) |
| **S2 `ZygoteService`** (`2× B200`) | `1x32x1024`, `4x128x1024` | `14.749 s` cold / `1.142 s` warm (**`12.91×`**) | `7.026 s` parent boot; `2` children reaped across GPUs `0, 1`; `cuInit`/CUDA-poisoned fork rejected fail-closed |
| **S3 `CompileCacheService`** (`2× B200`) | `2x64x1024`, `8x256x1024` | `2.626 s` cold / `1.512 s` warm | Alternating `procA`/`procB` warm hits (`1.445–1.619 s`, `51` files restored, `220,659 B`); `4`-proc `flock`, tamper & FP mismatch blocked |
| **S4 `AuxiliaryModelService`** (`2× B200`) | `b1_seq8_gen8`, `b2_seq17_gen20` | `1.512 s` cold / `51 µs` warm (`27–105 µs` hits) | `1.832 s` model load; `3` forward calls total; `v2 == v1` exact; `2,119,732,224 B` unchanged on `bump_version` (`leaked_or_doubled=False`) |
| **S5 `IndexedPrefetch` + `VersionedReplayBuffer`** | `short_1x8`, `batch_2x16` | `0.0004 s` index / `0.126–1.111 s` rollout | `RSIIDX01` (`12` items, cursor `4` restored); stale push/sample blocked; reset drained `4`, retained `0` (`epoch=1`, `v2`) |

See [`docs/mechanisms.md`](mechanisms.md) for the restart-boundary latency ladder and [`docs/engines.md`](engines.md) for per-engine verification summaries.
