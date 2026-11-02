#!/usr/bin/env python3
"""CPU-only protocol checks. No claim of Triton compilation or GPU correctness."""
import ast
import copy
import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from run_graph_gemm import kernel_result, full_result, archive_run


def main():
    with TemporaryDirectory() as tmp:
        out = Path(tmp)/'evidence'; out.mkdir()
        rows = [dict(M=m, leg=leg, sample=i, us_per_projection=100 if leg[0]=='A' else 90)
                for m in (1,4) for leg in ('A1','B1','B2','A2') for i in range(5)]
        def local(value):
            (out/'kernel-samples.json').write_text(json.dumps(value))
            return kernel_result(out)
        assert local(rows)['passed']
        bad = copy.deepcopy(rows)
        for row in bad:
            if row['M'] == 4 and row['leg'][0] == 'B':
                row['us_per_projection'] = 101
        assert not local(bad)['passed']  # No cherry-picked M1 promotion.
        for malformed in (rows[:-1], rows+[rows[0]], [dict(rows[0], us_per_projection=-1)]+rows[1:]):
            try:
                local(malformed)
            except ValueError:
                pass
            else:
                raise AssertionError('Malformed evidence accepted')
        a = {str(i):[10,10] for i in range(4)}
        b = {str(i):[9,9] for i in range(4)}
        assert full_result(dict(A=a,B=b))['ready_for_abba']
        b['3'] = [10.01,10.01]
        assert full_result(dict(A=a,B=b))['decision'] == 'NO_GAIN'
        formal = {leg:{str(i):[10 if leg[0]=='A' else 9]*5 for i in range(4)}
                  for leg in ('A1','B1','B2','A2')}
        assert full_result(formal)['decision'] == 'PERFORMANCE_CANDIDATE'
        formal['B2']['3'][0] = 10
        assert full_result(formal)['decision'] == 'NO_GAIN'
        # Partial failure evidence stays downloadable, including archive members.
        nested = out/'partial'; nested.mkdir(); (nested/'exit.json').write_text('{"exit_code":1}')
        with redirect_stdout(io.StringIO()):
            archive_run(out)
        assert (Path(str(out)+'.tar').stat().st_mode & 0o777) == 0o777
        with tarfile.open(str(out)+'.tar') as archive:
            assert all(member.mode & 0o777 == 0o777 for member in archive.getmembers())
    for path in [ROOT/'graph_gemm_specialization/kernel.py', ROOT/'graph_gemm_specialization/solution.py',
                 ROOT/'tools/graph_gemm_worker.py', ROOT/'tools/run_graph_gemm.py']:
        ast.parse(path.read_text())
    print('PASS: promotion/rejection, missing/duplicate samples, regression, formal separation, partial archive 777; GPU NOT_TESTED')


if __name__ == '__main__':
    main()
