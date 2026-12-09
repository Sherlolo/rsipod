"""CPU checks for production rank placement and shared-directory registration."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from multiprocessing.connection import Client, Listener
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest

from adapter import multirank_control, multirank_launch


def config(**overrides):
    return SimpleNamespace(**{
        "pp_size": 1, "dp_size": 1, "tp_size": 32, "nnodes": 8, "node_rank": 0,
        "attn_dp_size": 4, "enable_dp_attention_local_control_broadcast": False,
        "disaggregation_mode": "decode", "disaggregation_transfer_backend": "fake",
        **overrides,
    })


class MultirankLaunchTest(unittest.TestCase):
    def test_node_slices_cover_each_rank_once(self):
        for tp_size, nnodes, attn_dp_size in ((32, 8, 4), (40, 10, 5)):
            with self.subTest(tp_size=tp_size):
                ranks = [
                    list(multirank_launch.node_ranks(config(
                        tp_size=tp_size, nnodes=nnodes, attn_dp_size=attn_dp_size,
                        node_rank=node,
                    )))
                    for node in range(nnodes)
                ]
                self.assertEqual(ranks[0], [0, 1, 2, 3])
                self.assertEqual(ranks[-1], list(range(tp_size - 4, tp_size)))
                self.assertEqual([rank for group in ranks for rank in group], list(range(tp_size)))

    def test_rejects_other_layouts_and_real_transfers(self):
        for overrides in (
            {"pp_size": 2}, {"dp_size": 2}, {"tp_size": 30}, {"attn_dp_size": 3},
            {"node_rank": 8}, {"enable_dp_attention_local_control_broadcast": True},
            {"tokenizer_worker_num": 2}, {"disaggregation_transfer_backend": "mooncake"},
        ):
            with self.subTest(**overrides), self.assertRaises(ValueError):
                multirank_launch.node_ranks(config(**overrides))

    def test_registration_and_ping_use_the_existing_controller_protocol(self):
        with TemporaryDirectory(prefix="rsipod-test-") as folder, ExitStack() as resources:
            run_dir = Path(folder)
            socket_path = str(run_dir / "sched.sock")
            listener = resources.enter_context(Listener(socket_path, family="AF_UNIX"))
            workers = resources.enter_context(ThreadPoolExecutor(max_workers=2))
            stop = threading.Event()

            def worker(rank):
                info = {"rank": rank, "pid": os.getpid()}
                with Client(socket_path, family="AF_UNIX") as connection:
                    connection.send(info)
                    for _ in range(2):
                        if not connection.poll(5):
                            raise TimeoutError("Expected a scheduler ping")
                        command = connection.recv()
                        self.assertEqual(command["method"], "ping")
                        connection.send({"id": command["id"], "reply": {"ok": True, **info}})

            futures = [workers.submit(worker, rank) for rank in (1, 0)]
            with ExitStack() as connections:
                try:
                    multirank_launch.accept_schedulers(
                        listener, run_dir, 0, range(2), connections, stop,
                    )
                    for rank in range(2):
                        self.assertEqual(
                            (run_dir / f"rank-{rank:02d}.json").read_text(),
                            f'{{"rank": {rank}, "pid": {os.getpid()}, "node_rank": 0}}',
                        )
                        self.assertEqual(
                            multirank_control.request(run_dir / f"requests-{rank:02d}", "ping", timeout=5),
                            {"ok": True, "rank": rank, "pid": os.getpid()},
                        )
                    for result in futures:
                        result.result(timeout=5)
                finally:
                    stop.set()
