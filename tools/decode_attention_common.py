"""Frozen policy for the Q1-only experiment; independent of Torch/HIP."""
import json
import math
from pathlib import Path
import statistics as S

BASE = '3321e466a48562fc950f95c0ad7b91ebb06f97cc'
BRANCH = 'feat/graph-decode-attention'
SCALE = float.fromhex('0x1.a20bd60185886p-4')
ATOL, RTOL, RMS_LIMIT = 5e-5, 5e-5, 1e-5
FIXTURES = ('gaussian_20261101', 'gaussian_20261102', 'zero_qk', 'near_uniform', 'large_logits')
PIN_SHA = 'a1efe2f9bf7a8b08f41728a42755b5c0d4a00d94d11fe1303050de4d5bd52b10'
PIN_PATH = '/public/home/xdzs2026_b0651/cross-module-gemm-99daa135/.cache/torch_extensions/progen_mlp_native_d9b8d6505cff/progen_mlp_native_d9b8d6505cff.so'
ENTRIES = {'A': 'cross_module_gemm', 'B': 'graph_decode_attention'}
POLICY = dict(base=BASE, control=ENTRIES['A'], candidate=ENTRIES['B'],
              atol=ATOL, rtol=RTOL, rms_limit=RMS_LIMIT,
              local='all B1/B4/B8 x K33/K544: mean Graph attention time reduction >0%; no shape regression >=1%',
              screen='warmup=1 repeat=2; any load reduction >=2%; no load regression >=1%',
              formal='warmup=3 repeat=5 A1/B1/B2/A2; every load reduction >=1%; both pairs positive; max(B)<min(A)',
              profiler='only one control and one candidate attention call at B4/K544, after local timing; no model profiler',
              token='100% four-load public Tokens; control/candidate lifecycle outputs identical',
              automatic_retry=False, automatic_merge=False)


class Stop(RuntimeError):
    def __init__(self, decision, message):
        super().__init__(message)
        self.decision = decision


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def legacy_cases():
    return [(b, n, f) for b in (1,4,8)
            for n in ((32,33,64,128,256,512,513,544,575) if b==4 else (32,33,64,128,256,512,513,544))
            for f in FIXTURES]


def reduction(a, b):
    if not a or not b or any(not math.isfinite(x) or x<=0 for x in a+b):
        raise ValueError('Missing/nonfinite/nonpositive raw timings')
    return 100*(1-S.mean(b)/S.mean(a))


def screen_decision(a, b):
    if set(a)!=set(b) or len(a)!=4 or any(len(a[k])!=2 or len(b[k])!=2 for k in a):
        raise ValueError('Require all four loads, two samples/side')
    values = {k:reduction(a[k],b[k]) for k in a}
    return dict(passed=max(values.values())>=2 and min(values.values())>-1, reduction_percent=values)


def formal_decision(legs):
    if set(legs)!={'A1','B1','B2','A2'}:
        raise ValueError('Incomplete ABBA')
    keys = set(legs['A1'])
    if len(keys)!=4 or any(set(v)!=keys or any(len(xs)!=5 for xs in v.values()) for v in legs.values()):
        raise ValueError('Incomplete four-load ABBA samples')
    rows = []
    for k in sorted(keys):
        a=legs['A1'][k]+legs['A2'][k]; b=legs['B1'][k]+legs['B2'][k]
        value=reduction(a,b)
        pairs=[reduction(legs['A'+n][k],legs['B'+n][k]) for n in ('1','2')]
        rows.append(dict(load=k,reduction_percent=value,pair_reduction_percent=pairs,
                         separated=max(b)<min(a),passed=value>=1 and min(pairs)>0 and max(b)<min(a)))
    return dict(passed=all(r['passed'] for r in rows),loads=rows)


def metrics(torch, output, reference):
    y=output.detach().cpu().double(); r=reference.detach().cpu().double()
    finite=bool(torch.isfinite(y).all() and torch.isfinite(r).all())
    if not finite:
        return dict(passed=False,finite=False)
    e=(y-r).abs(); ratio=e/(ATOL+RTOL*r.abs())
    rms=float((e.square().mean()).sqrt()); bound=RMS_LIMIT*max(1,float(r.square().mean().sqrt()))
    def index(t):
        i=int(t.argmax()); result=[]
        for size in reversed(t.shape):
            result.append(i%size); i//=size
        return tuple(reversed(result))
    worst=index(ratio)
    return dict(passed=bool((ratio<=1).all()) and rms<=bound,finite=True,
                max_abs=float(e.max()),rms=rms,rms_bound=bound,max_tolerance_ratio=float(ratio.max()),
                max_relative_floor_1e_3=float((e/r.abs().clamp_min(1e-3)).max()),
                worst_index=list(worst),worst_candidate=float(y[worst]),worst_reference=float(r[worst]))


def bind_run_cache(out):
    """Keep the existing runtime setup, then route its caches into this session."""
    import os
    import sys
    import public_test as contest
    original=contest.configure_runtime
    root=Path(os.environ.get('PROGEN_DECODE_CACHE_ROOT',str(out/'cache')))
    def configure():
        original()
        for key,folder in {'TORCH_EXTENSIONS_DIR':'extensions','TMPDIR':'tmp',
                           'TRITON_CACHE_DIR':'triton','TORCHINDUCTOR_CACHE_DIR':'inductor',
                           'XDG_CACHE_HOME':'xdg','XDG_CONFIG_HOME':'config','TORCH_HOME':'torch',
                           'MIOPEN_USER_DB_PATH':'miopen','MIOPEN_CUSTOM_CACHE_DIR':'miopen'}.items():
            path=root/folder;path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
        (root/'config/miopen/miopen-lockfiles').mkdir(parents=True,exist_ok=True)
        sys.pycache_prefix=str(root/'python')
    contest.configure_runtime=configure
