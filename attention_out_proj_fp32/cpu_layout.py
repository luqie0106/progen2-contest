"""CPU-only counterexample/layout evidence, explicitly not DCU model evidence."""
import ast
import json
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity

root = Path(__file__).resolve().parents[1]
tree = ast.parse((root / 'progen2/models/progen/modeling_progen.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ProGenAttention')
fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_merge_heads')
ns = {}
exec(compile(ast.Module(body=[fn], type_ignores=[]), '<exact upstream merge AST>', 'exec'), ns)
rows = []
for batch, length in ((1, 32), (8, 32), (4, 32), (4, 512), (1, 1), (8, 1), (4, 1)):
    x = torch.randn(batch, 16, length, 96)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        y = ns['_merge_heads'](None, x, 16, 96)
    rows.append(dict(purpose='synthetic contiguous SDPA-output hypothesis, CPU only',
                     shape=list(x.shape), stride=list(x.stride()),
                     output_shape=list(y.shape), output_stride=list(y.stride()),
                     contiguous=y.is_contiguous(),
                     shares_storage=x.untyped_storage().data_ptr() == y.untyped_storage().data_ptr(),
                     events=[dict(name=e.key, calls=e.count, self_cpu_us=e.self_cpu_time_total,
                                  self_cpu_memory=e.self_cpu_memory_usage) for e in prof.key_averages()]))
print(json.dumps(dict(torch=torch.__version__, evidence=rows), indent=2))
