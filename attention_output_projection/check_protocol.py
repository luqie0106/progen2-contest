"""CPU checks for gate independence, diagnostics, frozen indexing and identities."""
import hashlib
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import torch
from protocol import compare, decisions
from run import validate_inventory
import supervise

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE/'frozen_protocol.json').read_text())


class ProtocolChecks(unittest.TestCase):
    def test_group_termination(self):
        # Static mocked check; actual POSIX termination remains a target-host check.
        with patch.object(supervise.signal,'SIGKILL',9,create=True), patch.object(supervise.os,'killpg',create=True) as kill, patch.object(supervise.time,'monotonic',side_effect=[0,11]):
            supervise.stop_group(12345)
            self.assertEqual(kill.call_args_list[0].args,(12345,supervise.signal.SIGTERM))
            self.assertEqual(kill.call_args_list[-1].args,(12345,supervise.signal.SIGKILL))
        with patch.object(supervise.os,'killpg',create=True,side_effect=ProcessLookupError) as kill:
            supervise.stop_group(12345)
            self.assertEqual(kill.call_count,1)
    def test_ulp(self):
        zero = torch.tensor([0.],dtype=torch.float32)
        self.assertEqual(compare(-zero,zero)['max_ulp'],0)
        self.assertEqual(compare(-zero,zero)['differing_elements'],1)
        for value,direction in ((1.,float('inf')),(-1.,float('-inf')),(0.,1.)):
            x = torch.tensor([value],dtype=torch.float32)
            y = torch.nextafter(x,torch.tensor([direction],dtype=torch.float32))
            self.assertEqual(compare(x,y)['max_ulp'],1)
        self.assertIsNone(compare(torch.tensor([float('nan')]),zero)['max_ulp'])
        self.assertFalse(compare(torch.tensor([float('inf')]),zero)['finite'])

    def test_independent_gate_and_incomplete(self):
        rows = [dict(key=s['key'],m=s['M'],variant=v,repeat=i,finite=True,differing_elements=0)
                for s in SPEC['samples'] for v in (-1,0,1) for i in range(3)]
        self.assertTrue(all(g['survivor'] for g in decisions(rows,SPEC['samples'],True)))
        self.assertFalse(any(g['survivor'] for g in decisions(rows,SPEC['samples'],False)))
        control = next(r for r in rows if r['m']==1 and r['variant']==-1)
        control['differing_elements']=1
        groups = decisions(rows,SPEC['samples'],True)
        m1 = [g for g in groups if g['m']==1]
        self.assertTrue(all(g['reference_control']=='failed' and g['candidate_numerical']=='passed'
                            and not g['survivor'] for g in m1))
        candidate = next(r for r in rows if r['m']==8 and r['variant']==0)
        candidate['differing_elements']=1
        groups = decisions(rows,SPEC['samples'],True)
        m8 = next(g for g in groups if g['m']==8 and g['variant']==0)
        self.assertEqual(m8['reference_control'],'passed')
        self.assertEqual(m8['candidate_numerical'],'failed')
        self.assertTrue(next(g for g in groups if g['m']==8 and g['variant']==1)['survivor'])
        rows = [r for r in rows if not (r['m']==4 and r['variant']==0 and r['repeat']==2)]
        self.assertEqual(next(g for g in decisions(rows,SPEC['samples'],True)
                              if g['m']==4 and g['variant']==0)['candidate_numerical'],'incomplete')
        with self.assertRaises(ValueError):
            decisions(rows+[rows[0]],SPEC['samples'],True)

    def test_frozen_sources_and_index_bounds(self):
        source = (HERE/'decode_gemv.hip').read_bytes()
        # Git stores LF; local Windows checkout may use CRLF.
        canonical = source.replace(b'\r\n',b'\n')
        self.assertEqual(hashlib.sha256(canonical).hexdigest(),SPEC['source_sha256'])
        original = subprocess.check_output(['git','-C',str(HERE),'show',
            '0f34bb9:attention_output_projection/decode_gemv.hip'])
        self.assertEqual(canonical,original)
        self.assertEqual(SPEC['compile_options'],['-O2','-std=c++17','-shared','-fPIC'])
        for lanes,rows in ((64,4),(256,1)):
            self.assertEqual(sorted(k for lane in range(lanes) for k in range(lane,1536,lanes)),list(range(1536)))
            outputs=[block*rows+row for block in range(1536//rows) for row in range(rows)]
            self.assertEqual(outputs,list(range(1536)))
            for m in (1,4,8):
                self.assertEqual(max(batch*1536+n for batch in range(m) for n in outputs),m*1536-1)
        self.assertEqual(len(validate_inventory(SPEC['samples'])),12)
        self.assertEqual({m:sum(s['M']==m for s in SPEC['samples']) for m in (1,4,8)},{1:3,4:6,8:3})


if __name__=='__main__':
    unittest.main()
