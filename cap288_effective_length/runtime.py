"""Place the existing runtime's caches inside this run's evidence directory."""
import json
import os
from pathlib import Path


def install_run_cache():
    import public_test as contest
    configure = contest.configure_runtime
    run = Path(os.environ['CAP288_EFFECTIVE_RUN'])

    def configure_runtime():
        root = contest.ROOT
        contest.ROOT = run
        try:
            configure()
        finally:
            contest.ROOT = root

    contest.configure_runtime = configure_runtime
    # All experiment workers run sequentially. Reuse immutable runtime hashes
    # across them after checking the actual path and file identity outside timing.
    import mlp_native_common as common
    original_sha = common.sha
    manifest = run/'identity-hashes.json'
    hashes = json.loads(manifest.read_text()) if manifest.exists() else {}

    def sha(path):
        path = Path(path).resolve()
        info = path.stat()
        stamp = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
        key = str(path)
        if key in hashes:
            if hashes[key]['stat'] != stamp:
                raise ValueError('Runtime file changed within this experiment: '+key)
            return hashes[key]['sha256']
        digest = original_sha(path)
        hashes[key] = dict(stat=stamp, sha256=digest)
        manifest.write_text(json.dumps(hashes, indent=2)+'\n')
        return digest

    common.sha = sha
