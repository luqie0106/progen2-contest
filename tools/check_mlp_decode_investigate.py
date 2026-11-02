#!/usr/bin/env python3
"""CPU-only configuration/status tests. Not a DCU numerical validation."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mlp_decode_investigate import ROOT, ROUTES, manifest


class Checks(unittest.TestCase):
    def test_fixed_selection(self):
        m = manifest()
        self.assertEqual(m['selected_routes'], ROUTES)
        for role, routes in ROUTES.items():
            self.assertEqual(set(routes), {'1','4','8'})
            for size, index in routes.items():
                self.assertEqual(index, m['previous_plans'][0][role][size])
        self.assertFalse(m['enabled_by_default'])
        self.assertEqual(m['gate2']['cases'], 24)
        self.assertIn('layer_past', m['routing']['native'])

    def test_preflight_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'run'
            cmd = [sys.executable, str(ROOT/'tools/mlp_decode_investigate.py'),
                   '--preflight-only', '--out', str(out)]
            subprocess.run(cmd, check=True)
            state = json.loads((out/'state.json').read_text())
            self.assertEqual(state['phases']['Phase 1'], 'BLOCKED')
            for i in range(2,7): self.assertEqual(state['phases'][f'Phase {i}'], 'NOT_RUN')
            self.assertIn('UNASSIGNED', (out/'REPORT.md').read_text())
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)


if __name__ == '__main__': unittest.main()
