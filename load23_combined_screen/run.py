"""One evidence package for two independent, predeclared Load2/3 screens."""
import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from run_storage import create_run_dir, set_run_permissions
from mlp_native_common import write
from load23_decode_diagnostic.run import run as layout_run
from load23_decode_diagnostic.layout_probe import review as layout_review
from load23_attention_tile64.run import run as attention_run, review as attention_review


def review(folder):
    return dict(layout=layout_review(folder / 'joined-layout'),
                attention=attention_review(folder / 'attention-tile64'),
                scope='Independent screens, not a combined inference candidate or formal acceptance')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accepted-cache-archive', type=Path)
    parser.add_argument('--native-so', type=Path)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--resume-from', type=Path,
                        help='Reuse a completed layout acquisition; run attention only')
    args = parser.parse_args()
    if args.review:
        report = review(args.review)
        if report != json.loads((args.review / 'report.json').read_text()):
            raise ValueError('Saved report differs')
        print(json.dumps(report, indent=2))
        print('COMBINED_SCREEN_OFFLINE_CHECK_PASS')
        return 0
    folder = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
    archive = folder.with_suffix('.tar')
    code = 1
    print('RESULT_DIRECTORY', folder, flush=True)
    try:
        if args.native_so is None or args.accepted_cache_archive is None:
            raise ValueError('Specify --native-so and --accepted-cache-archive')
        os.environ['PROGEN_MLP_NATIVE_SO'] = str(args.native_so.resolve(strict=True))
        write(folder / 'execution.json', dict(
            head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            order=['joined-layout', 'attention-tile64'],
            native=str(args.native_so), accepted_archive=str(args.accepted_cache_archive)))
        layout = folder / 'joined-layout'
        if args.resume_from:
            prior = args.resume_from.resolve(strict=True)
            for load in ('load2_b8_l32_g256', 'load3_b4_l32_g512'):
                if json.loads((prior / 'joined-layout' / (load + '-exit.json')).read_text()) != {'exit_code': 0}:
                    raise ValueError('Prior layout worker did not complete: ' + load)
            # Recompute the original committed-source and numerical checks
            # before reusing any samples. No DCU acquisition is repeated.
            layout_report = layout_review(prior / 'joined-layout')
            shutil.copytree(prior / 'joined-layout', layout, symlinks=True)
            write(layout / 'joined-layout.json', layout_report)
            write(folder / 'prior-evidence.json', dict(path=str(prior),
                  note='Completed layout acquisition reused after offline review; attention is new'))
        else:
            layout.mkdir()
            layout_run(layout, 'joined-layout', args.accepted_cache_archive)
        # A completed NO_GAIN is not an execution failure. Continue to the
        # independent attention screen; never retry or select samples.
        attention = folder / 'attention-tile64'
        attention.mkdir()
        attention_run(attention, args.accepted_cache_archive)
        report = review(folder)
        write(folder / 'report.json', report)
        print(json.dumps(report, indent=2), flush=True)
        code = 0
    except BaseException:
        write(folder / 'failure.json', dict(traceback=traceback.format_exc()))
        traceback.print_exc()
    finally:
        (folder / 'exit-code.txt').write_text(str(code) + '\n')
        set_run_permissions(folder)
        with tarfile.open(archive, 'w', dereference=False) as tar:
            tar.add(folder, arcname=folder.name)
        archive.chmod(0o777)
        print('EVIDENCE_TAR', archive, flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
