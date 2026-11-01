#!/usr/bin/env python3
"""Screen worker: runtime identity, real captures, Gate 1, then Gate 2."""
import argparse
from pathlib import Path
import sys
import traceback
from mlp_native_common import ROOT, write
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path)
    args=p.parse_args();out=args.out
    state=dict(status='running',phase='environment')
    def phase(name):
        state['phase']=name;write(out/'screen-state.json',state)
        print('BEGIN '+name,flush=True)
    try:
        phase('environment')
        import public_test as contest
        contest.configure_runtime()
        import torch
        from mlp_native_environment import environment,require_runtime
        observed=environment(torch);write(out/'environment.json',observed)
        require_runtime(torch,observed)
        phase('native_build')
        from mlp_native.runtime import load_native
        native=load_native()
        write(out/'native-api.json',dict(rocblas_version=native.version(),library=native.library(),
            implementation='C++ persistent handle; SGEMM or explicit FP32 gemm_ex solution; same stream',
            no_fast_math=True,excluded_solution=8880))
        phase('capture')
        from mlp_native_capture import capture
        with torch.inference_mode():
            solution,saved,weights=capture(out,torch,contest)
            phase('gate1')
            from mlp_native_screen import screen,mlp_gate
            shortlist=screen(out,torch,solution,saved,weights,native)
            if any(shortlist.values()):
                phase('gate2');mlp_gate(out,torch,solution,saved,shortlist,native)
            else:write(out/'gate2.json',dict(passed=False,reason='No confirmed Gate 1 winner'))
        write(out/'environment-after.json',environment(torch))
        state['status']='completed'
    except BaseException as exc:
        state.update(status='failed',error=str(exc),traceback=traceback.format_exc())
        raise
    finally:write(out/'screen-state.json',state)


if __name__=='__main__':main()
