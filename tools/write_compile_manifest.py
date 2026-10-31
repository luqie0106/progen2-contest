#!/usr/bin/env python3
"""Build a deterministic SHA-256 inventory for one explicitly selected run."""
import argparse
import hashlib
import json
import os
from pathlib import Path

MANIFEST_NAME = "evidence-manifest.json"
CACHE_DIR_NAME = "cache"
CACHE_SOURCE_SUFFIXES = {".py", ".json"}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scan(root, include_cache_source):
    files = []
    skipped = []
    excluded_cache_dirs = set()

    def walk(directory):
        # Sorting at every level makes the serialized inventory reproducible.
        with os.scandir(directory) as entries:
            children = sorted(entries, key=lambda entry: entry.name)
        for entry in children:
            path = Path(entry.path)
            relative = path.relative_to(root).as_posix()
            if relative == MANIFEST_NAME:
                continue
            if entry.is_symlink():
                # Never resolve or read the link target; it may leave this run.
                skipped.append({"path": relative, "reason": "symlink_not_followed"})
                continue
            if entry.is_dir(follow_symlinks=False):
                if entry.name == CACHE_DIR_NAME and not include_cache_source:
                    excluded_cache_dirs.add(relative)
                    continue
                walk(path)
                continue
            if not entry.is_file(follow_symlinks=False):
                skipped.append({"path": relative, "reason": "not_a_regular_file"})
                continue
            is_cache_source = CACHE_DIR_NAME in path.relative_to(root).parts
            if is_cache_source and (not include_cache_source or path.suffix not in CACHE_SOURCE_SUFFIXES):
                continue
            files.append({"path": relative, "bytes": entry.stat(follow_symlinks=False).st_size,
                          "sha256": _sha256(path),
                          "kind": "cache_source" if is_cache_source else "run_file"})

    walk(root)
    return files, sorted(skipped, key=lambda row: row["path"]), sorted(excluded_cache_dirs)


def build_manifest(run_root, status, include_cache_source=False):
    if status not in ("completed", "failed"):
        raise ValueError("status must be completed or failed")
    root_arg = Path(run_root).expanduser()
    if root_arg.is_symlink():
        raise ValueError("run root must be an explicitly selected directory, not a symlink")
    root = root_arg.resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"run root is not a directory: {root}")

    files, skipped, excluded_cache_dirs = _scan(root, include_cache_source)
    commit_path = root / "commit.txt"
    configuration_path = root / "configuration.txt"
    commit = commit_path.read_text(encoding="utf-8").strip() if commit_path.is_file() and not commit_path.is_symlink() else None
    configuration = None
    if configuration_path.is_file() and not configuration_path.is_symlink():
        configuration = [line for line in configuration_path.read_text(encoding="utf-8").splitlines()]

    return {
        "schema_version": 1,
        "run_root": str(root),
        "run_name": root.name,
        "declared_status": status,
        "status_semantics": "Caller-declared workflow status only; it does not certify correctness, consistency, or accounting.",
        "git_commit": commit,
        "configuration_lines": configuration,
        "cache_policy": ("Include cache .py/.json source and metadata files; exclude cache binaries and other files. "
                         "Cache artifacts may be shared across stages; file presence does not establish stage/process ownership."
                         if include_cache_source else
                         "Exclude directories named cache; run results, logs, ledgers, configuration, and sidecars remain inventoried."),
        "included_cache_source": include_cache_source,
        "files": files,
        "skipped_entries": skipped,
        "excluded_cache_directories": excluded_cache_dirs,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, help="One explicit run directory; no discovery of other runs")
    parser.add_argument("--status", choices=("completed", "failed"), required=True,
                        help="Caller-declared workflow status; not a correctness/accounting verdict")
    parser.add_argument("--include-cache-source", action="store_true",
                        help="Also hash .py/.json files under cache directories (never cache binaries)")
    args = parser.parse_args(argv)
    manifest = build_manifest(args.run_root, args.status, args.include_cache_source)
    output = Path(manifest["run_root"]) / MANIFEST_NAME
    output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Manifest: {output}")
    print(f"Files hashed: {len(manifest['files'])}; symlinks/special entries skipped: {len(manifest['skipped_entries'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
