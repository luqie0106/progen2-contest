"""Link successful synthetic checks to the exact Kernel used by real-input replay."""
import json
import tarfile

from residual_add_experiment.common import sha


def validate_link(extended, current_sources, current_environment):
    if extended.get('status') != 'completed' or extended.get('variant') != 'nan-right':
        raise ValueError('Requires completed nan-right extended evidence')
    if extended.get('passed_cases') != 60 or len(extended.get('cases', [])) != 60:
        raise ValueError('Requires all 60 extended cases')
    kernel = 'residual_add_experiment/kernel.py'
    expected = extended['provenance']['source_sha256'][kernel]
    if expected != current_sources[kernel]:
        raise ValueError('Current Kernel differs from the successfully extended-tested Kernel')
    for key in ('torch', 'hip', 'triton', 'device', 'torch_config'):
        if extended['environment'][key] != current_environment[key]:
            raise ValueError('Runtime differs from extended evidence: ' + key)
    return expected


def verify(path, current_sources, current_environment):
    from residual_add_experiment.review_extended import analyze
    reviewed = analyze(path)  # Full CPU hash/layout/bit-pattern review, not just a JSON boolean.
    with tarfile.open(path) as archive:
        matches = [m for m in archive.getmembers() if m.isfile() and m.name.endswith('/result/result.json')]
        if len(matches) != 1:
            raise ValueError('Ambiguous extended result')
        extended = json.load(archive.extractfile(matches[0]))
    kernel_sha = validate_link(extended, current_sources, current_environment)
    return {'status': 'verified', 'archive_sha256': sha(path), 'kernel_sha256': kernel_sha,
            'extended_run_commit': reviewed['run_commit'], 'verified_cases': reviewed['verified_cases'],
            'verified_files': reviewed['verified_files'], 'variant': 'nan-right',
            'scope': 'Only the exact tested Kernel and Torch/HIP/Triton/device/build are linked; capture must match current sources'}
