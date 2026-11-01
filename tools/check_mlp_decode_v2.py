#!/usr/bin/env python3
"""Dependency-free policy/routing tests, not hardware acceptance."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from mlp_native_decode_only.core import ROUTES, PHASE, phase_from_past, route


class Tensor:
    shape = (4,1,1536)
    dtype = 'torch.float32'
    device = 'cuda:0'
    is_cuda = True
    def numel(self): return 4*1536
    def dim(self): return len(self.shape)
    def is_contiguous(self): return True


class Tests(unittest.TestCase):
    def test_phase(self):
        self.assertEqual(phase_from_past(None),'prefill')
        past=Tensor(); past.shape=(4,16,32,96)
        self.assertEqual(phase_from_past((past,past)),'decode')
        self.assertEqual(PHASE.get(),'unknown')

    def test_route(self):
        x=Tensor(); w=Tensor(); w.shape=(6144,1536)
        self.assertTrue(route(x,w,w,'decode'))
        self.assertFalse(route(x,w,w,'prefill'))
        self.assertFalse(route(x,w,w,'unknown'))
        x.shape=(4,8,1536)
        self.assertFalse(route(x,w,w,'decode'))
        x=Tensor(); x.is_cuda=False
        self.assertFalse(route(x,w,w,'decode'))

    def test_fixed(self):
        self.assertEqual(ROUTES,{'fc_in':{1:9751,4:9639,8:8957},'fc_out':{1:10354,4:8891,8:9465}})


if __name__=='__main__': unittest.main()
