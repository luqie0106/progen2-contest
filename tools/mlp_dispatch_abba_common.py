"""Preregistered full-model MLP A/C ABBA policy; no model execution."""
import json
import math
from pathlib import Path
import statistics as S
import tarfile

from mlp_native_common import sha

GATE2_SHA='9eddca3cd9355e438695fffa486c6a9f0f01d31857d16c9da174c91dd54695b0'
GATE2_SESSION='results/mlp-dispatch-gate2/stability-repeat01'
TOKEN_SESSION='token-prerequisite/results/mlp-dispatch-tokens/20261101-175606'
CONFIG=dict(order=['A1','C1','C2','A2'],entries={'A':'qk_joint_rope','C':'mlp_block_dispatch'},
            warmup=3,repeat=5,seed=20261101,gate2_archive_sha256=GATE2_SHA,
            measurement='Unmodified tools/benchmark_inference.py synchronized generate wall time',
            decision='Existing joint-QK conservative rule: both process pairs faster and all C samples below all A samples in every load',
            profiler=False,automatic_retry=False,automatic_merge=False)
RUNTIME_FIELDS=('model_config','model_source_sha256','tokenizer_sha256','assets',
                'parameter_schema','attention_code','block_code','generate_code','reset_code',
                'deterministic_algorithms','seed','decode','parameter_count')


def read(root,name):return json.loads((root/name).read_text())


def unpack_gate2(archive,target):
    if sha(archive)!=GATE2_SHA:raise ValueError('Prerequisite Gate2 archive SHA256 differs')
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            n=Path(m.name)
            if n.is_absolute() or '..' in n.parts or not(m.isdir() or m.isfile()):
                raise ValueError('Unexpected prerequisite archive entry')
        tf.extractall(target)
    return target/GATE2_SESSION


def verify_manifest(root):
    manifest=read(root,'evidence-sha256.json')
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p!=root/'evidence-sha256.json'}
    if set(manifest)!=actual:raise ValueError('Evidence file coverage differs')
    for name,digest in manifest.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(root/name)!=digest:
            raise ValueError('Evidence hash mismatch: '+name)


def summarize(times):
    """Same conservative candidate rule as review_qk_joint_rope.benchmark.

    Ten per-side samples share two processes; no bootstrap significance claim.
    """
    rows=[]
    for load,stages in times.items():
        if set(stages)!=set(CONFIG['order']):raise ValueError('Incomplete process coverage')
        if any(len(xs)!=5 or any(not math.isfinite(x) or x<=0 for x in xs) for xs in stages.values()):
            raise ValueError('Need five finite positive timings per process and load')
        a=stages['A1']+stages['A2'];c=stages['C1']+stages['C2']
        pairs=[S.mean(stages['C1'])-S.mean(stages['A1']),S.mean(stages['C2'])-S.mean(stages['A2'])]
        rows.append(dict(load=load,times=stages,A_mean_s=S.mean(a),C_mean_s=S.mean(c),
                         reduction_percent=100*(1-S.mean(c)/S.mean(a)),
                         A_stdev_s=S.stdev(a),C_stdev_s=S.stdev(c),
                         A_cv=S.stdev(a)/S.mean(a),C_cv=S.stdev(c)/S.mean(c),
                         paired_C_minus_A_s=pairs,separated_samples=max(c)<min(a)))
    if len(rows)!=4:raise ValueError('Need all four workloads')
    a=sum(r['A_mean_s'] for r in rows);c=sum(r['C_mean_s'] for r in rows)
    decision=('NO_MEASURABLE_GAIN' if c>=a else 'PERFORMANCE_CANDIDATE'
              if all(r['separated_samples'] and all(d<0 for d in r['paired_C_minus_A_s']) for r in rows)
              else 'INCONCLUSIVE')
    return dict(decision=decision,loads=rows,A_sum_means_s=a,C_sum_means_s=c,
                reduction_percent=100*(1-c/a),decision_rule=CONFIG['decision'])
