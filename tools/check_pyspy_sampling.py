#!/usr/bin/env python3
"""Synthetic speedscope/command checks; no claim of real ptrace/native support."""
import unittest
import json
from pathlib import Path
import tempfile
import io
import subprocess
import signal
import sys
from types import SimpleNamespace
from unittest.mock import patch
from report_pyspy import profile_summary, native_smoke_supported, check_pair
from sample_pyspy import record_command, run_logged, run_attached, worker, wait_for_sampler, stop_owned_process


def fixture():
    return dict(shared=dict(frames=[
        dict(name="load_weights", file="loader.py"),
        dict(name="pyspy_generation_window", file="sample_pyspy.py"),
        dict(name="pyspy_decode_forward", file="sample_pyspy.py"),
        dict(name="hipLaunchKernel", file="/opt/lib/libamdhip64.so"),
        dict(name="pyspy_prefill_forward", file="sample_pyspy.py"),
        dict(name="c10::Dispatcher::call", file="Dispatcher.h"),
        dict(name="pyspy_native_smoke_window", file="sample_pyspy.py"),
        dict(name="PKCS5_PBKDF2_HMAC", file="/usr/lib/libcrypto.so.3"),
    ]), profiles=[dict(type="sampled", name="main", unit="seconds", startValue=0, endValue=.04,
                        samples=[[0], [1, 2, 3], [1, 4, 5], [1]], weights=[.01] * 4)])


class SamplingChecks(unittest.TestCase):
    def run_fake_worker(self, directory, mismatch=False):
        """Exercise orchestration/markers without claiming HIP execution."""
        root = Path(directory)
        (root / "public_test_data").mkdir()
        load = dict(id="fixture", new_tokens=8, batch_size=1, warmup_prefixes=["W"],
                    prefixes=["P"], reference_outputs=["AAAAAAAA"])
        (root / "public_test_data/public_cases.json").write_text(json.dumps(dict(loads=[load])))
        phases = []

        def forward():
            phases.append(sys._getframe(1).f_code.co_name)

        model = SimpleNamespace(forward=forward)

        def generate(prefixes, tokens):
            for _ in range(tokens):
                model.forward()
            return [("C" if mismatch and prefixes == ["P"] else "A") * tokens]

        solution = SimpleNamespace(model=model, reset=lambda: None, generate=generate, metadata={})
        contest = SimpleNamespace(configure_runtime=lambda: None, load_solution=lambda *a: solution,
                                  validate_outputs=lambda *a: None)
        torch = SimpleNamespace(__version__="fixture", version=SimpleNamespace(hip="fixture"),
            cuda=SimpleNamespace(is_available=lambda: True, set_device=lambda *a: None,
                                 get_device_name=lambda *a: "fixture", synchronize=lambda: None),
            get_num_threads=lambda: 1, get_num_interop_threads=lambda: 1,
            get_float32_matmul_precision=lambda: "highest",
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False))))
        args = SimpleNamespace(smoke=False, mode="control", submission="baseline", load="fixture",
                               tokens=8, seconds=2, wait_for_sampler=False)
        with patch.dict(sys.modules, public_test=contest, torch=torch), \
             patch("sample_pyspy.ROOT", root), \
             patch("sample_pyspy.sampling_source_state", return_value={"commit": "fixture"}), \
             patch("sample_pyspy.time.monotonic", side_effect=[0, 0, 3]):
            if mismatch:
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    worker(args, root / "output")
            else:
                worker(args, root / "output")
        self.assertIs(model.forward, forward)
        return json.loads((root / "output/worker.json").read_text()), phases

    def test_worker_marks_generation_and_restores_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            result, phases = self.run_fake_worker(directory)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["runs"]), 1)
        self.assertEqual(result["runs"][0]["same"], 8)
        self.assertEqual(phases[-8:], ["pyspy_prefill_forward"] + ["pyspy_decode_forward"] * 7)
        self.assertNotIn("pyspy_prefill_forward", phases[:-8])

    def test_worker_persists_mismatch_and_restores_forward(self):
        with tempfile.TemporaryDirectory() as directory:
            result, _ = self.run_fake_worker(directory, mismatch=True)
        self.assertEqual(result["status"], "failed")
        self.assertIn("mismatch", result["error"])
        self.assertEqual(result["runs"], [])

    def test_failed_profiler_stops_its_own_child_group(self):
        with patch("sample_pyspy.subprocess.Popen") as popen, patch("sample_pyspy.os.killpg") as kill:
            process = popen.return_value.__enter__.return_value
            process.pid = 12345
            process.wait.return_value = 3
            with self.assertRaises(subprocess.CalledProcessError):
                run_logged(["fake"], io.StringIO())
            self.assertTrue(popen.call_args.kwargs["start_new_session"])
            kill.assert_called_once_with(12345, signal.SIGTERM)

    def test_loading_excluded_and_generation_phases_retained(self):
        summary, filtered = profile_summary(fixture())
        self.assertEqual(summary["all_thread_samples"], 4)
        self.assertEqual(summary["generation_stack_samples"], 3)
        self.assertEqual(summary["phase_sample_counts"], dict(decode=1, prefill=1, generation_other=1))
        self.assertEqual(summary["generation_samples_with_native_frame"], 2)
        self.assertEqual(filtered["profiles"][0]["samples"], [[1, 2, 3], [1, 4, 5], [1]])
        self.assertAlmostEqual(filtered["profiles"][0]["endValue"], .03)

    def test_native_smoke_requires_extension_not_python_only(self):
        data = fixture()
        self.assertFalse(native_smoke_supported(data))
        data["profiles"][0]["samples"] = [[6], [6, 7]]
        data["profiles"][0]["weights"] = [.01, .01]
        self.assertTrue(native_smoke_supported(data))
        data["shared"]["frames"][7] = dict(name="PBKDF2_python_wrapper", file="hashlib.py")
        self.assertFalse(native_smoke_supported(data))

    def test_no_gil_filter_or_startup_duration_limit(self):
        command = record_command("/bin/py-spy", "output.json", 12345, 100)
        self.assertIn("--native", command)
        self.assertIn("--idle", command)
        self.assertNotIn("--gil", command)
        self.assertNotIn("--duration", command)
        self.assertNotIn("--", command)
        self.assertEqual(command[-2:], ["--pid", "12345"])

    def test_worker_requires_sampler_release(self):
        with tempfile.TemporaryDirectory() as directory, patch("sample_pyspy.sys.stdin", io.StringIO("")):
            with self.assertRaisesRegex(RuntimeError, "did not release"):
                wait_for_sampler(SimpleNamespace(wait_for_sampler=True), Path(directory))

    def run_attached_fixture(self, worker_exit=0, sampler_exit=0, sampler_ready=True):
        """Real local child processes; the recorder is a stub, not ptrace."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "worker.py"
            target.write_text(
                "import sys, os, json, time\nfrom pathlib import Path\n"
                "folder = Path(sys.argv[1])\n"
                "ready = folder / 'capture-ready.json'\n"
                "ready.with_suffix('.tmp').write_text(json.dumps(dict(pid=os.getpid())))\n"
                "ready.with_suffix('.tmp').replace(ready)\n"
                "assert sys.stdin.readline() == 'sample\\n'\n"
                "(folder / 'released').write_text('yes')\n"
                "time.sleep(.15)\n"
                f"sys.exit({worker_exit})\n")
            recorder = root / "recorder"
            recorder.write_text(f"#!{sys.executable}\n" +
                "import sys, os, time\n"
                "pid = int(sys.argv[sys.argv.index('--pid') + 1])\n" +
                ("print('Sampling process 100 times a second.', flush=True)\n"
                 "while True:\n"
                 "    try: os.kill(pid, 0)\n"
                 "    except ProcessLookupError: break\n"
                 "    time.sleep(.02)\n" if sampler_ready else "") +
                f"sys.exit({sampler_exit})\n")
            recorder.chmod(0o755)
            with (root / "capture.log").open("w") as log:
                result = run_attached(str(recorder), root / "output.json",
                                      [sys.executable, str(target), str(root)], 100, log)
            self.assertTrue((root / "released").is_file())
            return result

    def test_pid_attach_handshake_and_both_exit_codes(self):
        result = self.run_attached_fixture()
        self.assertEqual(result["worker_exit_code"], 0)
        self.assertEqual(result["sampler_exit_code"], 0)
        self.assertIn("--pid", result["sampler_command"])

    def test_attached_worker_failure_is_not_accepted(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_attached_fixture(worker_exit=9)
        self.assertEqual(error.exception.returncode, 9)

    def test_attached_recorder_failure_after_worker_is_not_accepted(self):
        with self.assertRaises(subprocess.CalledProcessError) as error:
            self.run_attached_fixture(sampler_exit=7)
        self.assertEqual(error.exception.returncode, 7)

    def test_recorder_startup_failure_cleans_up_waiting_worker(self):
        with patch("sample_pyspy.stop_owned_process", wraps=stop_owned_process) as stop:
            with self.assertRaisesRegex(RuntimeError, "before sampling was ready"):
                self.run_attached_fixture(sampler_exit=7, sampler_ready=False)
        self.assertEqual(stop.call_count, 2)
        self.assertTrue(all(call.args[0].poll() is not None for call in stop.call_args_list))

    def test_malformed_samples_do_not_get_silently_reweighted(self):
        data = fixture()
        data["profiles"][0]["weights"] = []
        with self.assertRaisesRegex(ValueError, "lengths differ"):
            profile_summary(data)

    def test_offline_pair_checks_identity_and_sampled_overhead(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = dict(commit="fixture", branch="exp/rope-sdpa", diff_sha256="fixture")
            (root / "manifest.json").write_text(json.dumps(dict(status="completed", source=source,
                                                               variants=["baseline", "rope_sdpa"])))
            smoke = fixture()
            smoke["profiles"][0].update(samples=[[6, 7]], weights=[.01])
            (root / "smoke").mkdir()
            (root / "smoke/native.speedscope.json").write_text(json.dumps(smoke))
            for variant in ("baseline", "rope_sdpa"):
                for mode in ("control", "native"):
                    folder = root / variant / mode
                    folder.mkdir(parents=True)
                    result = dict(status="completed", submission=variant, mode=mode, source=source,
                        torch="fixture", hip="fixture", device_name="fixture", cpu_threads=1,
                        backend="sdpa-auto", layout="native", tokens=8, load="fixture", batch_size=1,
                        cpu_interop_threads=8, float32_matmul_precision="highest", matmul_allow_tf32=False,
                        cpu_affinity=[0], runtime_environment={},
                        runs=[dict(wall_s=1.1 if mode == "native" else 1., main_thread_cpu_s=.8,
                                   same=8, total=8)])
                    (folder / "worker.json").write_text(json.dumps(result))
                    if mode == "native":
                        (folder / "native.speedscope.json").write_text(json.dumps(fixture()))
            report = check_pair(root)
            self.assertEqual(len(report["variants"]), 2)
            self.assertAlmostEqual(report["variants"][0]["sampled_to_control_ratio"], 1.1)
            self.assertTrue((root / "rope_sdpa/native/generation.speedscope.json").is_file())
            path = root / "rope_sdpa/native/worker.json"
            changed = json.loads(path.read_text())
            changed["cpu_threads"] = 2
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, "Mixed source"):
                check_pair(root)


if __name__ == "__main__":
    unittest.main()
