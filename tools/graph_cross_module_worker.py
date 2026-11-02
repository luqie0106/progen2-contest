#!/usr/bin/env python3
"""Bias/GELU bit gates and inherited full four-load Graph/Benchmark checks."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlp_native_common import write, sha
from graph_dataflow_worker import main as benchmark, observe
from cross_module_gemm_worker import runtime, record_model

SOURCES = ['graph_cross_module_dataflow/kernel.py', 'graph_cross_module_dataflow/solution.py',
           'mlp_fusion/triton_gelu.py', 'mlp_fusion/gelu.py', 'mlp_native/native.cpp',
           'mlp_native/runtime.py', 'mlp_block_dispatch/solution.py', 'mlp_block_dispatch/core.py',
           'tools/graph_cross_module_worker.py', 'tools/run_graph_cross_module.py',
           'tools/run_graph_cross_module_server.sh']


def pin_native(out):
    # Explicit artifact identity supplied by the operator; do not rebuild accepted code.
    path = Path(os.environ['PROGEN_DATAFLOW_NATIVE_SO']).resolve()
    expected = os.environ['PROGEN_DATAFLOW_NATIVE_SHA256']
    if path.stem != 'progen_mlp_native_d9b8d6505cff' or sha(path) != expected:
        raise ValueError('Native artifact identity mismatch')
    spec = importlib.util.spec_from_file_location(path.stem, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    from mlp_native import runtime as native_runtime
    native_runtime.load_native = lambda: native
    sys.modules[path.stem] = native
    write(out/'native-pin.json', dict(path=str(path), sha256=sha(native.__file__)))


def equal_bits(torch, a, b):
    return torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def gate(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    status = dict(passed=False, mode='gate', failure_kind='RUNTIME_FAILURE')
    try:
        paths = [*SOURCES, 'graph_dataflow_fusion/solution.py', 'graph_dataflow_fusion/kernel.py',
                 'cross_module_gemm/solution.py', 'cross_module_gemm/core.py',
                 'full_step_graph/solution.py', 'full_step_graph/kernel.py',
                 'attention_rope_layout/kernel.py', 'tools/graph_dataflow_worker.py',
                 'tools/run_graph_dataflow.py',
                 'tools/benchmark_inference.py', 'public_test.py']
        write(out/'identity.json', dict(commit=subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            sources={p:sha(ROOT/p) for p in paths}))
        torch, contest, env = runtime(out)
        pin_native(out)
        from graph_cross_module_dataflow.solution import Solution
        from mlp_fusion.triton_gelu import fused_gelu
        solution = Solution(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json', 'cuda:0')
        record_model(out, solution)
        direct = solution._bias_gelu
        rows = []
        with torch.inference_mode():
            for batch in (1, 4, 8):
                packed = torch.randn((batch, 1, 7*solution.width), device=solution.device)
                raw = packed[..., 3*solution.width:]
                bias = solution._joined_biases[0]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = direct(raw, bias)
                pointer = captured.data_ptr()
                # Mutating source between replays proves fresh reads from the joined buffer.
                for repeat in range(3):
                    packed.normal_()
                    before = packed.clone()
                    expected = fused_gelu(raw + bias)
                    eager = direct(raw, bias)
                    graph.replay()
                    passed = (equal_bits(torch, expected, eager) and equal_bits(torch, expected, captured)
                              and equal_bits(torch, before, packed) and captured.data_ptr() == pointer)
                    rows.append(dict(batch=batch, repeat=repeat, bitwise=passed,
                                     input_stride=list(raw.stride()), output_pointer=pointer))
                    write(out/'kernel.json', rows)
                    if not passed:
                        torch.save(dict(raw=raw, bias=bias, expected=expected, eager=eager,
                                        captured=captured, before=before, after=packed), out/'kernel-failure.pt')
                        status['failure_kind'] = 'NUMERICAL_FAILURE'
                        raise ValueError('Bias-GELU bitwise/input-immutability failure')
        # Check actual joined-GEMM inputs at all 27 layers, then uninstrumented full Graph.
        numerical = []
        def checked(raw, bias):
            expected = fused_gelu(raw + bias)
            actual = direct(raw, bias)
            passed = equal_bits(torch, expected, actual)
            numerical.append(dict(bitwise=passed, stride=list(raw.stride())))
            write(out/'actual-input.json', numerical)
            if not passed:
                torch.save(dict(raw=raw, bias=bias, expected=expected, actual=actual), out/'actual-input-failure.pt')
                status['failure_kind'] = 'NUMERICAL_FAILURE'
                raise ValueError('Actual joined input bitwise failure')
            return actual
        cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
        solution.decode_mode = 'eager'
        solution._bias_gelu = checked
        for case in cases:
            if solution.generate(case['prefixes'], 2) != [r[:2] for r in case['reference_outputs']]:
                status['failure_kind'] = 'NUMERICAL_FAILURE'
                raise ValueError('Actual-input Token failure')
        if len(numerical) != 108:
            raise ValueError('Incomplete 27-layer actual-input coverage')
        solution._bias_gelu = direct
        solution.decode_mode = 'graph'
        solution._key = None
        observe(solution, out, torch)
        for case in cases:
            if solution.generate(case['prefixes'], case['new_tokens']) != case['reference_outputs']:
                status['failure_kind'] = 'NUMERICAL_FAILURE'
                raise ValueError('Full Token failure: '+case['id'])
        # Same shape alternate input -> original, without caller reset, checks replay isolation.
        for case in cases:
            solution.generate(case['warmup_prefixes'], case['new_tokens'])
            if solution.generate(case['prefixes'], case['new_tokens']) != case['reference_outputs']:
                status['failure_kind'] = 'NUMERICAL_FAILURE'
                raise ValueError('Request isolation failure: '+case['id'])
        status = dict(passed=True, mode='gate', full_tokens=4608, actual_inputs=len(numerical))
    except BaseException as exc:
        status['error'] = str(exc)
        if 'Nonfinite logits' in str(exc):
            status['failure_kind'] = 'NUMERICAL_FAILURE'
        raise
    finally:
        write(out/'status.json', status)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('gate', 'screen', 'abba'), required=True)
    p.add_argument('--side', choices=('A', 'B'), default='B')
    args = p.parse_args()
    if args.mode == 'gate':
        gate(args)
    else:
        benchmark(args, entries=('graph_dataflow_fusion', 'graph_cross_module_dataflow'),
                  extra_sources=SOURCES, setup=pin_native)
