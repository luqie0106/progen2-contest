"""Shared CPU/HIP diagnostic and independent shape-level decisions."""
import torch


def compare(observed, ref):
    finite = bool(observed.isfinite().all() & ref.isfinite().all())
    delta = (observed-ref).abs()
    def ordered(value):
        bits = value.contiguous().view(torch.int32).to(torch.int64)
        return torch.where(bits < 0, 0x80000000-(bits & 0x7fffffff), 0x80000000+bits)
    return dict(finite=finite,
                differing_elements=int((observed.view(torch.int32)!=ref.view(torch.int32)).sum()),
                max_abs=float(delta.max()) if finite else None,
                max_rel=float((delta/ref.abs().clamp_min(torch.finfo(torch.float32).tiny)).max()) if finite else None,
                max_ulp=int((ordered(observed)-ordered(ref)).abs().max()) if finite else None)


def decisions(numerical, samples, completed):
    groups = []
    for m in (1,4,8):
        keys = {tuple(s['key']) for s in samples if s['M']==m}
        def judge(variant):
            records = [r for r in numerical if r['m']==m and r['variant']==variant]
            identities = [(tuple(r['key']),r['repeat']) for r in records]
            if len(set(identities))!=len(identities):
                raise ValueError('Duplicate observation')
            if any(k not in keys or repeat not in range(3) for k,repeat in identities):
                raise ValueError('Unexpected observation')
            if any(not r['finite'] or r['differing_elements'] for r in records):
                return 'failed'
            return 'passed' if set(identities)=={(k,i) for k in keys for i in range(3)} else 'incomplete'
        reference = judge(-1)
        for variant in (0,1):
            candidate = judge(variant)
            groups.append(dict(m=m,variant=variant,sample_keys=[list(k) for k in sorted(keys)],
                               reference_control=reference,candidate_numerical=candidate,
                               survivor=completed and candidate=='passed' and reference=='passed',
                               performance_authorized=False))
    return groups
