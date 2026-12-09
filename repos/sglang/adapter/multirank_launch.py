"""Launch an SGLang Attention DP HTTP service with RSIPod control on every TP rank."""

import argparse
import asyncio
import contextlib
import functools
import os
from multiprocessing.connection import Client, Listener
from pathlib import Path
import stat
import tempfile
import threading

from adapter import multirank_control


def node_ranks(cfg):
    """Return the local scheduler ranks for a fixed PP1 Attention DP deployment."""
    if (
        cfg.pp_size != 1
        or cfg.dp_size != 1
        or cfg.nnodes < 1
        or not 0 <= cfg.node_rank < cfg.nnodes
        or cfg.tp_size < 1
        or cfg.tp_size % cfg.nnodes
        or cfg.attn_dp_size < 2
        or cfg.tp_size % cfg.attn_dp_size
        or cfg.enable_dp_attention_local_control_broadcast
        or getattr(cfg, "tokenizer_worker_num", 1) != 1
        or getattr(cfg, "is_ep_scale_joiner", False)
    ):
        raise ValueError("Expected fixed PP1 Attention DP with global control, one tokenizer and even TP placement")
    if cfg.disaggregation_mode != "decode" or cfg.disaggregation_transfer_backend != "fake":
        raise ValueError("The multi-rank launcher requires decode-only fake transfer")

    ranks_per_node = cfg.tp_size // cfg.nnodes
    first_rank = cfg.node_rank * ranks_per_node
    return range(first_rank, first_rank + ranks_per_node)


def accept_schedulers(listener, run_dir, node_rank, expected, connections, stop):
    """Publish a rank receipt after confirming the worker responds on its control connection."""
    registered = set()
    for _ in expected:
        connection = connections.enter_context(listener.accept())
        for _ in range(30):
            if stop.is_set():
                return
            if connection.poll(1):
                break
        else:
            raise TimeoutError("Scheduler registration handshake timed out")
        record = connection.recv()
        rank = record["rank"]
        if type(rank) is not int or rank not in expected or rank in registered:
            raise RuntimeError(f"Unexpected or duplicate scheduler rank {rank}")
        if type(record["pid"]) is not int or record["pid"] <= 0:
            raise RuntimeError(f"Invalid scheduler PID for rank {rank}")

        connection.send({"id": 1, "method": "ping", "payload": None})
        if not connection.poll(30):
            raise TimeoutError(f"Rank {rank} did not answer RSIPod ping")
        reply = connection.recv()
        if reply != {"id": 1, "reply": {"ok": True, **record}}:
            raise RuntimeError(f"Rank {rank} returned an invalid RSIPod receipt")

        inbox = run_dir / f"requests-{rank:02d}"
        inbox.mkdir(mode=0o700)
        thread = threading.Thread(target=multirank_control.relay, args=(inbox, connection, stop), daemon=True)
        thread.start()
        connections.callback(thread.join, 1)
        multirank_control.write(run_dir / f"rank-{rank:02d}.json", {**record, "node_rank": node_rank})
        registered.add(rank)
        print(f"RSIPod registered and pinged scheduler rank {rank}", flush=True)


def _gap_lifespan(lifespan, folder):
    @contextlib.asynccontextmanager
    async def with_gap_control(application):
        async with lifespan(application) as state:
            task = asyncio.create_task(multirank_control.gap_dispatch(folder))
            try:
                yield state
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    return with_gap_control


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--rsipod-hcu", action="store_true")
    options, sglang_args = parser.parse_known_args()
    if options.rsipod_hcu:
        from hcu_sglang.compat.aiter import bootstrap_aiter_compat

        bootstrap_aiter_compat()

    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.entrypoints import http_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    from adapter import agent

    load_plugins()
    server_args = prepare_server_args(sglang_args)
    server_args.resolve_once()
    cfg = resolving_view(server_args)
    expected = node_ranks(cfg)
    run_dir = Path(os.environ["RSIPOD_HCU_RUN_DIR"]).resolve(strict=True)
    mode = run_dir.stat().st_mode
    if not stat.S_ISDIR(mode) or mode & 0o077:
        raise ValueError("RSIPOD_HCU_RUN_DIR must be a private shared directory")

    lifespan = http_server.app.router.lifespan_context
    if cfg.node_rank == 0:
        gap_inbox = run_dir / "gap"
        gap_inbox.mkdir(mode=0o700)
        http_server.app.router.lifespan_context = _gap_lifespan(lifespan, gap_inbox)

    stop = threading.Event()

    def register(listener):
        with contextlib.ExitStack() as connections:
            try:
                accept_schedulers(listener, run_dir, cfg.node_rank, expected, connections, stop)
                stop.wait()
            except Exception as error:
                if not stop.is_set():
                    stop.set()
                    (run_dir / f"node-{cfg.node_rank}.error").write_text(repr(error) + "\n")
                    raise

    try:
        with tempfile.TemporaryDirectory(prefix="rsipod-sglang-") as scratch:
            socket_path = str(Path(scratch) / "scheduler.sock")
            with Listener(socket_path, family="AF_UNIX", backlog=len(expected)) as listener:
                registration = threading.Thread(target=register, args=(listener,), daemon=True)
                registration.start()
                entry = functools.partial(
                    agent.run_scheduler_entry,
                    socket_path,
                    "sglang.srt.managers.scheduler",
                    http_server.run_scheduler_process,
                    arm_tier_a=not options.rsipod_hcu,
                )
                try:
                    http_server.launch_server(server_args, run_scheduler_process_func=entry)
                finally:
                    stop.set()
                    try:
                        kill_process_tree(os.getpid(), include_parent=False)
                    finally:
                        # Wake registration if the engine stopped before spawning its schedulers.
                        if registration.is_alive() and not all(
                            (run_dir / f"rank-{rank:02d}.json").is_file() for rank in expected
                        ):
                            with contextlib.suppress(OSError):
                                with Client(socket_path, family="AF_UNIX"):
                                    pass
                        registration.join(timeout=2)
    finally:
        http_server.app.router.lifespan_context = lifespan


if __name__ == "__main__":
    main()
