"""Reuse the integrated Token/Graph/lifecycle and unmodified Benchmark worker."""
import argparse
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from cap288_effective_length.runtime import install_run_cache
install_run_cache()
import full_step_graph_worker as worker
import torch
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

p = argparse.ArgumentParser()
p.add_argument('--out', type=Path, required=True)
p.add_argument('--entry', choices=('control', 'candidate'), required=True)
p.add_argument('--mode', choices=('tokens', 'bench'), required=True)
args = p.parse_args()
original_run = worker.run


def run(out, side, mode):
    worker.ENTRIES[side] = 'long_kv_attention' if args.entry == 'control' else 'cap288_effective_length'
    return original_run(out, side, mode)


worker.run = run
sys.argv = ['worker.py', '--out', str(args.out), '--entry', 'integration', '--mode', args.mode]
runpy.run_path(str(ROOT/'long_kv_attention/worker.py'), run_name='__main__')
