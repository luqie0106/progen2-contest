"""Shared acquisition/review policy for the observed server workspace artifacts."""

# Exact root paths observed in session.AB5y1n, not general file-type exemptions.
ALLOWED_UNTRACKED = frozenset({
    'checkpoints', 'checkpoints/',
    'fixed-attention-results.tar.gz',
    'low-precision-evidence.tar.gz',
    'precision-point-results.tar.gz',
    'precision-review-results.tar.gz',
    'tunableop_results0.csv',
})


def validate_workspace_status(status):
    rejected = [line for line in status.splitlines()
                if not (line.startswith('?? ') and line[3:] in ALLOWED_UNTRACKED)]
    if rejected:
        raise ValueError('Uncommitted source or unknown untracked paths:\n' + '\n'.join(rejected))


def validate_benchmark_status(status, branch, expected_workspace):
    lines = status.splitlines()
    if not lines or lines[0].split('...')[0] != '## ' + branch:
        raise ValueError('Unexpected benchmark branch status')
    workspace = '\n'.join(lines[1:])
    validate_workspace_status(workspace)
    if workspace != expected_workspace:
        raise ValueError('Benchmark workspace differs from acquisition manifest')
