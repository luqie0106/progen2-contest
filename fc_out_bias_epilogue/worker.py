"""Reuse the integrated long-KV worker and its existing Token/Graph observers."""
import argparse
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]
from fc_out_bias_epilogue.graph_nodes import CaptureNodes
from fc_out_bias_epilogue.runtime import install_run_cache
install_run_cache()
from mlp_native_common import write
import full_step_graph_worker as worker
import torch
torch.set_float32_matmul_precision('highest')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--entry', choices=('control', 'candidate'), required=True)
parser.add_argument('--mode', choices=('tokens', 'bench'), required=True)
args = parser.parse_args()
original_run = worker.run
original_end = torch.cuda.CUDAGraph.capture_end
snapshots = []


def capture_end(graph):
    snapshots.append(CaptureNodes().snapshot(torch.cuda.current_stream()))
    return original_end(graph)


def run(out, side, mode):
    worker.ENTRIES[side] = 'long_kv_attention' if args.entry == 'control' else 'fc_out_bias_epilogue'
    return original_run(out, side, mode)


worker.run = run
torch.cuda.CUDAGraph.capture_end = capture_end
sys.argv = ['worker.py', '--out', str(args.out), '--entry', 'integration', '--mode', args.mode]
try:
    runpy.run_path(str(ROOT/'long_kv_attention/worker.py'), run_name='__main__')
finally:
    if args.out.exists():
        write(args.out/'graph-nodes.json', snapshots)
