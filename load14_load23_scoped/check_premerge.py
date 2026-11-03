"""CPU-only checks of frozen ABBA aggregation and route rejection."""
import copy
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from load14_load23_scoped.premerge import summarize, check_control_captures, STAGES


def main():
    raws = {stage: dict(loads=[dict(load_id=str(i),runs=[dict(time_s=t)]*5)
                              for i,t in enumerate([10]*4 if stage.startswith('A') else [10,9.6,9.7,10])])
            for stage in STAGES}
    report = summarize(raws)
    assert report['decision']=='MERGE_ACCEPT'
    assert len(report['loads'][0]['samples_s']['A1'])==5
    assert report['loads'][1]['mirror_reduction_pct']['2']>0
    failed = copy.deepcopy(raws)
    failed['B2']['loads'][0]['runs']=[dict(time_s=10.1184)]*5
    assert summarize(failed)['decision']=='NO_GAIN'
    failed = copy.deepcopy(raws)
    failed['B2']['loads'][1]['runs']=[dict(time_s=10.01)]*5
    assert summarize(failed)['decision']=='NO_GAIN'
    rows = [dict(shape=[b,c],projection='joined_gemm_inductor.solution.Solution._joined_projection',
                 attention=('attention_cap288.solution.fused_attention' if c==288 else
                            'long_kv_attention.solution.Solution._long_attention'),fused_step=True,
                 calls=dict(_joined_projection=108,_attention_fn=108,_rope_cache=108,_compiled_tail=104))
            for b,c in ((1,288),(8,288),(4,544),(4,576))]
    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        path = folder/'capture-callables.json'
        path.write_text(json.dumps(rows))
        check_control_captures(folder)
        rows[-1]['attention']='wrong'
        path.write_text(json.dumps(rows))
        try:
            check_control_captures(folder)
        except ValueError:
            pass
        else:
            raise AssertionError('Wrong dispatch accepted')
    print('CPU_CHECK_PASS: aggregation, mirror regression, dispatch rejection (not DCU validation)')


if __name__=='__main__':
    main()
