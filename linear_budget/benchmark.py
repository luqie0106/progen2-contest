"""Original benchmark, unchanged timers; record actual runtime after completion."""
import argparse
from pathlib import Path
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from linear_budget.policy import POSITIONS
from linear_budget.probe import write

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(exist_ok=False)
    import public_test as contest
    contest.configure_runtime()
    original=contest.load_solution
    holder={}
    def load(*a,**kw):
        solution=original(*a,**kw);holder['solution']=solution
        return solution
    contest.load_solution=load
    sys.argv=['benchmark_inference.py','--submission','load23_scoped','--device','cuda:0',
              '--warmup','3','--repeat','5','--measurement-timestamps','--output-root',str(args.out/'raw')]
    for name in POSITIONS:sys.argv+=['--load',name]
    runpy.run_path(str(ROOT/'tools/benchmark_inference.py'),run_name='__main__')
    import torch
    from linear_budget.runtime import identity
    write(args.out/'runtime.json',identity(holder['solution'],torch))
