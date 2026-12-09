import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from adapter import agent
from adapter.lab import SglangLab


class DataParallelControlTest(unittest.TestCase):
    def test_replicated_and_attention_dp_have_distinct_rank_counts(self):
        lab = SglangLab.__new__(SglangLab)
        lab.config = {}
        with patch.object(agent, "_resolve_server_arg", getattr_from_args):
            for dp in (1, 2, 4):
                lab.engine = SimpleNamespace(server_args=SimpleNamespace(tp_size=2, dp_size=dp))
                self.assertEqual(lab._control_topology(), (2 * dp, dp > 1, False))
            lab.engine.server_args = SimpleNamespace(tp_size=8, attn_dp_size=4)
            self.assertEqual(lab._control_topology(), (8, True, False))

    def test_busy_rank_refuses_idle_and_releases_only_its_own_gap(self):
        gap_queue = queue.Queue()
        scheduler = SimpleNamespace(_rsipod_rank=3, is_fully_idle=lambda: False)

        def command(method, gap):
            box, done = {}, threading.Event()
            gap_queue.put((method, gap, box, done))
            self.assertTrue(done.wait(2))
            return box["reply"]

        with patch.dict(agent._STATE, gap_queue=gap_queue):
            thread = threading.Thread(target=agent.rsipod_gap,
                                      args=(scheduler, "gap-2", True), daemon=True)
            thread.start()
            try:
                self.assertEqual(command("park", "gap-2"),
                                 {"ok": True, "rank": 3, "gap_id": "gap-2", "idle": False})
                self.assertFalse(command("release_gap", "gap-1")["ok"])
                self.assertTrue(thread.is_alive())
            finally:
                command("release_gap", "gap-2")
                thread.join(2)
            self.assertFalse(thread.is_alive())


def getattr_from_args(args, name):
    return getattr(args, name, None)
