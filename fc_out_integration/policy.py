"""Independent current-integration experiment; previous NO-GO stays unchanged."""
from load23.confirm_policy import compare

BASE = '2ba9c3a83f5585c1a90fee70ff471f9ba1c053f6'
DONOR = 'c7957b52fa1ea270c2c594f893667b6bd81e222c'
ORDER = ('A1','B1','B2','A2')
STAGES = ('tokens-A','tokens-B',*ORDER)
LOADS = ('load1_b1_l32_g256','load2_b8_l32_g256','load3_b4_l32_g512','load4_b4_l512_g64')
POLICY = dict(base=BASE, donor=DONOR, order=list(ORDER), warmup=3, repeat=5,
              control='load14_load23_scoped (exact frozen integration export)',
              candidate='submission -> fc_out_integration',
              requests=[[8,32,256],[4,32,512]],
              guards='Load2/3 each >=1% mean reduction, both mirrors positive, strict sample separation; every load pooled and each mirror regression strictly <1%; sum of means decreases',
              numeric='Full public/timed Tokens exact; original mixed-route lifecycle; six same-capacity boundaries; unchanged local FP32 acceptance and binaries',
              profiler=False, automatic_retry=False, automatic_merge=False)


def summarize(samples):
    if tuple(samples) != LOADS or any(set(v) != set(ORDER) for v in samples.values()):
        raise ValueError('Four complete loads and ABBA required')
    result = compare(samples, 'A','B',{1:1,2:1},(1,2))
    return dict(decision='PERFORMANCE_PASS_PENDING_ENGINEERING_REVIEW' if result['passed'] else 'NO_GO',
                comparison=result, policy=POLICY, merge='NOT_DONE', official_score='NOT_MEASURED')
