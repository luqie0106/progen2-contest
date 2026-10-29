#!/usr/bin/env python3
"""Subprocess/log integration only; does not run model or DCU code."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from run_compile_stage import run_stage


class StageChecks(unittest.TestCase):
    def test_success_preserves_stderr_without_flooding_console(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = run_stage(root, 'fixture', [sys.executable, '-c',
                                 'import sys; print("progress"); print("recompile detail",file=sys.stderr)'])
            self.assertEqual(code, 0)
            self.assertIn('progress', out.getvalue())
            self.assertNotIn('recompile detail', out.getvalue() + err.getvalue())
            self.assertIn('recompile detail', (root / 'fixture.stderr.log').read_text())
            ledger = [json.loads(r) for r in (root / 'stages.jsonl').read_text().splitlines()]
            self.assertEqual([r['event'] for r in ledger], ['start', 'end'])
            self.assertEqual(ledger[-1]['status'], 'completed')

    def test_failure_preserves_exit_and_displays_error_tail(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = run_stage(root, 'fixture', [sys.executable, '-c',
                                 'import sys; print("failure detail",file=sys.stderr); sys.exit(7)'])
            self.assertEqual(code, 7)
            self.assertIn('failure detail', err.getvalue())
            ledger = [json.loads(r) for r in (root / 'stages.jsonl').read_text().splitlines()]
            self.assertEqual(ledger[-1]['returncode'], 7)
            self.assertEqual(ledger[-1]['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
