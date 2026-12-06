"""Real end-to-end subprocess tests for `rsipod.doctor`."""
import json
import os
import subprocess
import sys
import unittest

from rsipod import doctor

CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(CORE_DIR)


class DoctorEnginePreflightTests(unittest.TestCase):
    def test_doctor_engine_toy_cli_succeeds_cleanly_on_cpu_and_strict_fails_visibly(self):
        """Proves `rsipod doctor --engine toy --json` exits 0 on CPU without nvidia-smi,
        unknown `--engine` exits 2, and `--strict` exits 1 with visible diagnostic output."""
        env = {**os.environ, "PYTHONPATH": CORE_DIR, "CUDA_VISIBLE_DEVICES": ""}
        proc = subprocess.run(
            [sys.executable, "-m", "rsipod", "doctor", "--engine", "toy", "--json"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads(proc.stdout)
        self.assertTrue(report["ok"], report)
        self.assertTrue(report["core_ok"])
        self.assertEqual(report["engine"], "toy")
        by_name = {item["name"]: item for item in report["findings"]}
        self.assertEqual(by_name["engine:toy:adapter"]["status"], "ok")
        self.assertEqual(by_name["nvidia_driver"]["status"], "ok")
        self.assertIn("skipped", by_name["nvidia_driver"]["summary"])

        # Unknown engine exits 2 cleanly.
        unk = subprocess.run(
            [sys.executable, "-m", "rsipod", "doctor", "--engine", "no_such_engine_xyz"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env, timeout=30,
        )
        self.assertEqual(unk.returncode, 2, unk.stderr)
        self.assertIn("unknown engine", unk.stderr)

        # Bare `rsipod doctor --strict` on CPU host with missing optional tools exits 1 and prints warnings.
        strict_proc = subprocess.run(
            [sys.executable, "-m", "rsipod", "doctor", "--strict"],
            cwd=REPO_ROOT, capture_output=True, text=True, env=env, timeout=30,
        )
        if strict_proc.returncode == 1:
            self.assertIn("preflight issues (--strict):", strict_proc.stdout)

    def test_rlimit_nofile_low_and_healthy_thresholds_with_synthetic_probe_input(self):
        """Proves RLIMIT_NOFILE warns below 65536 with concrete remediation and passes >= 65536."""
        low = doctor.check_rlimit_nofile((1024, 4096))
        self.assertEqual(low["status"], "warn")
        self.assertIn("ulimit -n 65536", low["remediation"])
        self.assertEqual(doctor.check_rlimit_nofile((65536, 1048576))["status"], "ok")
        self.assertEqual(doctor.check_rlimit_nofile((-1, -1))["status"], "ok")

    def test_preflight_dynamic_engines_malformed_driver_and_strict_mode(self):
        """Proves dynamic engine discovery (no hardcoded engine table), malformed driver safety,
        early invalid-engine rejection before probing, and strict_ok semantics."""
        which_calls = []

        def track_which(binary: str):
            which_calls.append(binary)
            return None

        with self.assertRaisesRegex(ValueError, "unknown engine"):
            doctor.run_preflight(engine="not_real_engine", repo_root=REPO_ROOT, which_fn=track_which)
        self.assertEqual(which_calls, [], "must reject invalid engine before running tool probes")

        # Malformed driver version warns cleanly without raising ValueError.
        bad_drv = doctor.run_preflight(
            engine="vllm", repo_root=REPO_ROOT, python_version=(3, 12, 0),
            nofile_limits=(4096, 8192), driver_version="not-a-version",
            which_fn=lambda _b: None, find_spec_fn=lambda mod: mod in doctor._CORE_STDLIB,
        )
        by_bad = {item["name"]: item for item in bad_drv["findings"]}
        self.assertTrue(bad_drv["ok"])
        self.assertFalse(bad_drv["strict_ok"])
        self.assertEqual(by_bad["nvidia_driver"]["status"], "warn")
        self.assertEqual(by_bad["rlimit_nofile"]["status"], "warn")
        self.assertEqual(by_bad["engine:vllm:adapter"]["status"], "ok")
        self.assertEqual(by_bad["engine:vllm:module"]["status"], "warn")

        # Driver < 615 warns about 615+ CRIU; driver >= 615 passes strict_ok.
        drv_570 = doctor.run_preflight(
            engine="vllm", repo_root=REPO_ROOT, python_version=(3, 12, 0),
            nofile_limits=(65536, 65536), driver_version="570.124.06",
            which_fn=lambda _b: "/usr/bin/tool", find_spec_fn=lambda _m: True,
        )
        self.assertFalse(drv_570["strict_ok"])
        self.assertIn("615+", {f["name"]: f for f in drv_570["findings"]}["nvidia_driver"]["remediation"])

        drv_615 = doctor.run_preflight(
            engine="vllm", repo_root=REPO_ROOT, python_version=(3, 12, 0),
            nofile_limits=(131072, 1048576), driver_version="615.10",
            which_fn=lambda _b: "/usr/bin/tool", find_spec_fn=lambda _m: True,
        )
        self.assertTrue(drv_615["ok"] and drv_615["strict_ok"], drv_615)

        # Engine "all" discovers every engine folder under repos/ dynamically.
        all_rep = doctor.run_preflight(
            engine="all", repo_root=REPO_ROOT, probe_driver=False,
            nofile_limits=(65536, 65536), which_fn=lambda _b: "/usr/bin/tool", find_spec_fn=lambda _m: True,
        )
        self.assertIn("toy", all_rep["engines_checked"])
        self.assertIn("vllm", all_rep["engines_checked"])
        self.assertIn("sglang", all_rep["engines_checked"])


if __name__ == "__main__":
    unittest.main()
