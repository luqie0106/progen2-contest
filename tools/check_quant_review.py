"""CPU-only regression checks for suite resumption and ambiguous module scopes."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AttributionTests(unittest.TestCase):
    def test_ambiguous_modules_stay_unassigned_in_both_orders(self):
        tool = load_tool('attribute_copies')
        scopes = [dict(cat='user_annotation', name='module::' + n, ts=0, dur=10,
                       pid=1, tid=1) for n in ('a', 'b')]
        events = [dict(cat='cpu_op', ph='X', name='aten::copy_', ts=2, dur=4,
                       pid=1, tid=1, args={'External id': 1}),
                  dict(cat='cuda_runtime', ph='X', ts=3, dur=1, pid=1, tid=1,
                       args={'External id': 1, 'correlation': 2}),
                  dict(cat='gpu_memcpy', ph='X', ts=20, dur=3,
                       args={'correlation': 2})]
        for annotations in (scopes, scopes[::-1]):
            rows = tool.attribute(annotations + events)
            self.assertIsNone(rows[0]['module_path'])
            self.assertEqual(rows[0]['module_evidence'], 'cpu-B-ambiguous')
            self.assertEqual(tool.module_summary(rows)[0]['module_group'], 'no-module-scope')
            self.assertEqual(tool.pair_summary(rows)[0]['module_group'], 'no-module-scope')
        scopes[1]['dur'] = 8
        self.assertEqual(tool.attribute(scopes + events)[0]['module_path'], 'module::b')


class SuiteTests(unittest.TestCase):
    def test_shell_selection_resume_and_summary(self):
        bash = shutil.which('bash')
        if os.name == 'nt':
            bash = 'C:/Program Files/Git/bin/bash.exe'
        if not bash:
            self.skipTest('bash unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'tools').mkdir()
            (root / 'public_test_data').mkdir()
            for name in ('run_quant_suite.sh', 'quant_suite_results.py'):
                shutil.copy(ROOT / 'tools' / name, root / 'tools' / name)
            (root / 'public_test_data/public_cases.json').write_text('{"loads":[{"id":"test"}]}')
            (root / 'tools/benchmark_inference.py').write_text('''import json, os, pathlib, sys, time
args = sys.argv
out = pathlib.Path(args[args.index('--output-root')+1]) / str(time.time_ns())
out.mkdir(parents=True)
repeat = int(args[args.index('--repeat')+1])
data = dict(status='failed' if os.environ.get('FAIL') else 'completed',
 quant_suite_id=os.environ['QUANT_SUITE_ID'], repeat_per_load=repeat,
 finished_utc=out.name, loads=[dict(load_id='test', runs=[dict(time_s=2, consistency_rate=1)]*repeat)])
(out/'result.json').write_text(json.dumps(data))
sys.exit(1 if os.environ.get('FAIL') else 0)
''')
            (root / 'public_test.py').write_text('def configure_runtime(): pass\n')
            (root / 'tools/torch.py').write_text('''import os
from types import SimpleNamespace
__version__ = os.environ.get('TEST_TORCH', '2.4.1')
version = SimpleNamespace(hip=os.environ.get('TEST_HIP', '6.1'))
def device(value):
    return SimpleNamespace(type='cuda', index=int(value.split(':')[1]))
def get_num_threads(): return int(os.environ.get('OMP_NUM_THREADS', '1'))
def get_num_interop_threads(): return 1
cuda = SimpleNamespace(is_available=lambda: True, current_device=lambda: 0,
 get_device_properties=lambda index: SimpleNamespace(name=os.environ.get('TEST_DEVICE', 'BW'),
 uuid=None if os.environ.get('UNKNOWN_DEVICE') else 'physical-' + str(index), gcnArchName='gfx936'))
''')
            subprocess.run(['git', 'init', '-q', str(root)], check=True)
            subprocess.run(['git', '-C', str(root), 'add', '.'], check=True)
            env = dict(os.environ, OUT=str(root / 'out'), LOG=str(root / 'log'), WARMUP='1', REPEAT='1')
            def run(*args, **overrides):
                return subprocess.run([bash, 'tools/run_quant_suite.sh', *args], cwd=root,
                                      env=dict(env, **overrides), capture_output=True, text=True)
            self.assertEqual(run('unknown').returncode, 2)
            failed = run('linear-bf16', FAIL='1')
            self.assertEqual(failed.returncode, 1, failed.stdout + failed.stderr)
            success = run('linear-bf16')
            self.assertEqual(success.returncode, 0, success.stdout + success.stderr)
            self.assertNotIn('SKIP', success.stdout)
            cached = run('3-linear-bf16')
            self.assertEqual(cached.returncode, 0, cached.stdout + cached.stderr)
            self.assertIn('SKIP', cached.stdout)
            for overrides in ({'HIP_VISIBLE_DEVICES': '1'}, {'ROCR_VISIBLE_DEVICES': '1'},
                              {'CUDA_VISIBLE_DEVICES': '1'}, {'DEVICE': 'cuda:1'},
                              {'OMP_NUM_THREADS': '2'}, {'TEST_TORCH': '2.5'},
                              {'TEST_HIP': '6.2'}, {'TEST_DEVICE': 'other'}):
                changed_runtime = run('linear-bf16', **overrides)
                self.assertEqual(changed_runtime.returncode, 0,
                                 changed_runtime.stdout + changed_runtime.stderr)
                self.assertNotIn('SKIP', changed_runtime.stdout)
            for _ in range(2):
                unknown = run('linear-bf16', UNKNOWN_DEVICE='1')
                self.assertEqual(unknown.returncode, 0, unknown.stdout + unknown.stderr)
                self.assertNotIn('SKIP', unknown.stdout)
            completed = [p for p in (root/'out/3-linear-bf16').glob('*/result.json')
                         if json.loads(p.read_text())['status'] == 'completed'][0]
            newer = completed.parent.parent / 'newest'
            newer.mkdir()
            data = json.loads(completed.read_text())
            data['finished_utc'] = '9999'
            data['loads'][0]['runs'][0]['time_s'] = 9
            (newer/'result.json').write_text(json.dumps(data))
            latest = run('linear-bf16')
            self.assertEqual(latest.returncode, 0, latest.stdout + latest.stderr)
            self.assertIn('9.0000', latest.stdout)
            changed = run('linear-bf16', REPEAT='2')
            self.assertEqual(changed.returncode, 0, changed.stdout + changed.stderr)
            self.assertNotIn('SKIP', changed.stdout)
            self.assertNotIn('1-linear-fp16', changed.stdout)
            # Corrupt results are ignored; a newer matching result wins summary selection.
            results = list((root/'out/3-linear-bf16').glob('*/result.json'))
            newest = max((p for p in results if p.parent.name != 'newest'), key=lambda p: p.parent.name)
            self.assertIn(str(newest.parent.name), changed.stdout)
            newest.write_text('{broken')
            rerun = run('linear-bf16', REPEAT='2')
            self.assertEqual(rerun.returncode, 0, rerun.stdout + rerun.stderr)
            self.assertNotIn('SKIP', rerun.stdout)


if __name__ == '__main__':
    unittest.main()
