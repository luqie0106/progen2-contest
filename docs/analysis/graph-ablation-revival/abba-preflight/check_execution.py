"""Local fault injection only: never import Torch or launch a GPU benchmark."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('execution_checks', HERE/'execution_checks.py')
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
HEAD = 'f'*40


class Identity(unittest.TestCase):
    def test_real_git_checks(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {'PYTHONPATH':'', 'PYTHONHOME':'', 'BASH_ENV':''}):
            root = Path(td)
            def git(*args):
                return subprocess.check_output(['git', '-C', td, *args], stderr=subprocess.STDOUT).decode().strip()
            git('init', '-q', '-b', 'feat/graph-ablation-revival')
            (root/'source.py').write_text('value=1\n')
            (root/'.gitignore').write_text('ignored/\n__pycache__/\n*.pyc\n')
            git('add', '.')
            git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'fixture')
            head = git('rev-parse', 'HEAD')
            self.assertFalse(checks.git_identity(root, head)['errors'])
            self.assertIn('HEAD mismatch', checks.git_identity(root, HEAD)['errors'])
            git('switch', '-qc', 'wrong')
            self.assertIn('Branch mismatch', checks.git_identity(root, head)['errors'])
            git('switch', '-q', 'feat/graph-ablation-revival')
            (root/'source.py').write_text('value=2\n')
            self.assertIn('Tracked or staged changes', checks.git_identity(root, head)['errors'])
            git('add', 'source.py')
            self.assertIn('Tracked or staged changes', checks.git_identity(root, head)['errors'])
            (root/'source.py').write_text('value=1\n')
            self.assertTrue(checks.git_identity(root, head)['staged_changes'])
            self.assertIn('Tracked or staged changes', checks.git_identity(root, head)['errors'])
            (root/'source.py').write_text('value=2\n')
            git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'changed fixture')
            head = git('rev-parse', 'HEAD')
            (root/'shadow.py').write_text('raise RuntimeError("never imported")\n')
            self.assertTrue(checks.git_identity(root, head)['unsafe_untracked'])
            (root/'shadow.py').unlink()  # Test-owned file only.
            (root/'evidence.tar.gz').write_bytes(b'not used as model input')
            self.assertFalse(checks.git_identity(root, head)['errors'])
            (root/'ignored').mkdir();(root/'ignored/shadow.py').write_text('pass\n')
            self.assertTrue(checks.git_identity(root, head)['ignored_import_shadows'])
            (root/'ignored/shadow.py').unlink()
            with patch.dict(os.environ, {'PYTHONPATH':'/unreviewed'}):
                self.assertIn('Unreviewed Python/Shell import environment', checks.git_identity(root, head)['errors'])


class Storage(unittest.TestCase):
    def test_mount_path_space_and_write(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td);home=root/'persistent';home.mkdir()
            record=lambda fs: json.dumps({'filesystems':[dict(target=str(home),source='server:/home',fstype=fs,options='rw')]})
            with patch.object(checks, 'PERSISTENT', home), patch.object(checks.subprocess, 'check_output', return_value=record('nfs4')), patch.object(checks.shutil, 'disk_usage', return_value=type('Usage', (), {'free':checks.MIN_FREE+1})()):
                self.assertEqual(checks.storage(str(home/'runs'))['mount']['fstype'], 'nfs4')
                for fs in ('overlay','tmpfs','ext4'):
                    with patch.object(checks.subprocess, 'check_output', return_value=record(fs)), self.assertRaisesRegex(ValueError, 'actual:'):
                        checks.storage(str(home))
                with self.assertRaisesRegex(ValueError, 'absolute'): checks.storage('relative')
                with self.assertRaisesRegex(ValueError, 'outside'): checks.storage(str(root/'persistent-other'))
                (home/'escape').symlink_to(root)
                with self.assertRaisesRegex(ValueError, 'outside'): checks.storage(str(home/'escape/runs'))
                with patch.object(checks.shutil, 'disk_usage', return_value=type('Usage', (), {'free':0})()), self.assertRaisesRegex(ValueError, 'Insufficient'):
                    checks.storage(str(home))
                with patch.object(checks.os, 'access', return_value=False), self.assertRaisesRegex(ValueError, 'writable'):
                    checks.storage(str(home))
                with patch.object(checks.subprocess, 'check_output', side_effect=FileNotFoundError('findmnt')), self.assertRaises(FileNotFoundError):
                    checks.storage(str(home))


class Shell(unittest.TestCase):
    def fixture(self, root, case):
        bin = root/'bin';bin.mkdir();parent=root/'persistent';parent.mkdir()
        def tool(name, source):
            path=bin/name;path.write_text('#!'+sys.executable+'\n'+source);path.chmod(0o755)
        tool('git', 'print("'+HEAD+'")\n')  # EXIT summary only; git checks have separate real-Git tests.
        tool('python', '''import sys,os,json,pathlib,signal,time
args=[a for a in sys.argv[1:] if a not in ('-I','-u')]
case=os.environ['CASE']
if args[0].endswith('execution_checks.py'):
 mode=args[1]
 if mode=='storage':
  if case in ('storage-fail','bad-arguments'):raise RuntimeError('injected mount mismatch overlay')
  print(json.dumps(dict(parent=args[2],mount={'fstype':'mock-nfs'},free_bytes=100*1024**3)));sys.exit(0)
 if mode=='git':
  pathlib.Path(args[3]).write_text(json.dumps(dict(head=os.environ['HEAD'],fixture=True)))
  if case in ('git-fail','head-fail'):raise RuntimeError('injected identity failure')
  sys.exit(0)
 if mode=='device':
  pathlib.Path(args[2],'identity.json').write_text('{"fixture":true}')
  print('preflight evidence',flush=True)
  if case=='preflight-fail':raise RuntimeError('injected preflight failure')
  sys.exit(0)
 if mode=='complete' and case=='complete-fail':raise RuntimeError('injected COMPLETE failure')
 os.execv(sys.executable,[sys.executable]+sys.argv[1:])
if args[0].endswith('check_graph_ablation.py'):
 print('contract log retained')
 sys.exit(3 if case=='contract-fail' else 0)
if args[0].endswith('run_graph_ablation.py'):
 p=pathlib.Path(args[args.index('--out')+1]);p.mkdir();(p/'raw-evidence').write_text('raw retained')
 with open(os.environ['CALLS'],'a') as f:f.write(p.name+'\\n')
 if case=='archive-exists':
  pathlib.Path(str(p.parent)+'-'+p.name+'.tar.gz').write_text('existing archive untouched')
 print('worker log retained',flush=True)
 if case in ('sigint','sigterm'):
  def stopped(sig,frame):
   pathlib.Path(os.environ['SIGNAL_MARKER']).write_text(str(sig));sys.exit(143)
  signal.signal(signal.SIGTERM,stopped)
  pathlib.Path(os.environ['READY']).write_text('ready')
  time.sleep(30)
 sys.exit(7 if case=='run-fail' else 0)
if args[0].endswith('review_graph_ablation.py'):
 p=pathlib.Path(args[1]);v=p.name
 print(json.dumps(dict(phase='abba',variants={v:dict(status='COMPLETED',loads={'load1_b1_l32_g256':dict(decision='INCONCLUSIVE'),'load2_b8_l32_g256':dict(decision='INCONCLUSIVE')})})))
 sys.exit(8 if case=='review-fail' else 0)
os.execv(sys.executable,[sys.executable]+sys.argv[1:])
''')
        tool('tar', 'import sys,os\ncase=os.environ["CASE"]\nif case=="tar-fail" or (case=="archive-read-fail" and "-tzf" in sys.argv):sys.exit(9)\nos.execv('+repr(shutil.which('tar'))+',["tar"]+sys.argv[1:])\n')
        tool('sha256sum', 'import sys,os\nif os.environ["CASE"]=="sha-fail":sys.exit(10)\nif os.environ["CASE"]=="sha-verify-fail" and "-c" in sys.argv:sys.exit(11)\nos.execv('+repr(shutil.which('sha256sum'))+',["sha256sum"]+sys.argv[1:])\n')
        tool('tee', 'import sys,os\nif os.environ["CASE"]=="tee-fail":\n data=sys.stdin.read();open(sys.argv[1],"w").write(data);sys.exit(12)\nos.execv('+repr(shutil.which('tee'))+',["tee"]+sys.argv[1:])\n')
        return parent,dict(os.environ,PATH=str(bin)+':'+os.environ['PATH'],CASE=case,HEAD=HEAD,
            CALLS=str(root/'calls'),READY=str(root/'ready'),SIGNAL_MARKER=str(root/'signal-marker'))

    def test_fault_matrix(self):
        cases=('success','bad-arguments','storage-fail','preflight-fail','contract-fail','run-fail','tee-fail','review-fail',
               'complete-fail','tar-fail','archive-exists','archive-read-fail','sha-fail','sha-verify-fail','git-fail','head-fail','sigint','sigterm')
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as td:
                root=Path(td);parent,env=self.fixture(root,case)
                p=subprocess.Popen(['bash',str(HERE/'run_two_abba.sh'),'bad' if case=='bad-arguments' else HEAD,str(parent)],env=env,
                    stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,start_new_session=True)
                if case in ('sigint','sigterm'):
                    deadline=time.monotonic()+10
                    while not (root/'ready').exists() and time.monotonic()<deadline and p.poll() is None:time.sleep(.02)
                    self.assertTrue((root/'ready').exists())
                    p.send_signal(signal.SIGINT if case=='sigint' else signal.SIGTERM)
                output=p.communicate(timeout=15)[0]
                self.assertEqual(p.returncode,0 if case=='success' else 130 if case=='sigint' else 143 if case=='sigterm' else 3 if case=='contract-fail' else 1, output)
                sessions=[x for x in parent.glob('abba-two-*') if x.is_dir()]
                if case in ('storage-fail','bad-arguments'):
                    self.assertFalse(sessions);self.assertIn('EVIDENCE_DIRECTORY_NOT_CREATED',output)
                    print('PASS',case,'exit',p.returncode,'no persistent SESSION',file=sys.stderr);continue
                self.assertEqual(len(sessions),1);session=sessions[0]
                self.assertIn('FINAL_RC='+str(p.returncode),(Path(str(session)+'.final-status.txt')).read_text())
                calls=(root/'calls').read_text().splitlines() if (root/'calls').exists() else []
                expected=[] if case in ('preflight-fail','contract-fail','git-fail','head-fail') else ['revive_double_add','no_joint'] if case=='success' else ['revive_double_add']
                self.assertEqual(calls,expected,output)
                if calls:self.assertEqual((session/'revive_double_add/raw-evidence').read_text(),'raw retained')
                if case in ('sigint','sigterm'):self.assertEqual((root/'signal-marker').read_text(),str(signal.SIGTERM))
                archives=list(parent.glob('*.tar.gz'))
                self.assertEqual(len(archives),2 if case=='success' else 1,output)
                print('PASS',case,'exit',p.returncode,'workers',calls,'archives',len(archives),file=sys.stderr)
                if case=='archive-exists':
                    self.assertEqual(archives[0].read_text(),'existing archive untouched');continue
                if case=='tar-fail':continue
                for arc in archives:
                    # Test actual contents, including original logs and partial failures.
                    with tarfile.open(arc) as tar:
                        names=tar.getnames()
                        self.assertTrue(any(n.endswith('storage.json') for n in names))
                        self.assertFalse(any(n.endswith('archive-status.txt') or n.endswith('.sha256') for n in names))
                        if calls:self.assertTrue(any(n.endswith('revive_double_add/raw-evidence') for n in names))
                    status=Path(str(arc)+'.archive-status.txt').read_text()
                    if case not in ('archive-read-fail','sha-fail','sha-verify-fail'):
                        subprocess.run([shutil.which('sha256sum'),'-c',str(arc)+'.sha256'],check=True,stdout=subprocess.DEVNULL)
                        self.assertIn('HASH_VERIFY_RC=0',status)
                if case=='preflight-fail':self.assertIn('injected preflight failure',(session/'device-preflight.log').read_text())
                if case=='contract-fail':self.assertIn('contract log retained',(session/'local-contract-check.log').read_text())


if __name__=='__main__': unittest.main(verbosity=2)
