"""Create distinct, branch-labelled directories for local experiment records."""
from datetime import datetime, timezone
from pathlib import Path
import re
import subprocess
from tempfile import mkdtemp


def create_run_dir(root: Path, project_root: Path) -> Path:
    branch = subprocess.run(["git", "-C", str(project_root), "branch", "--show-current"],
                            capture_output=True, text=True)
    label = branch.stdout.strip() if branch.returncode == 0 else ""
    label = re.sub(r"[^A-Za-z0-9._-]+", "-", label).strip(".-")[:80] or "detached"
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(mkdtemp(prefix=f"{stamp}-{label}-", dir=root))
