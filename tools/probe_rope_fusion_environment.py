#!/usr/bin/env python3
"""Collect RoPE fusion prerequisites; never compile kernels or run inference."""
import argparse
import dataclasses
import hashlib
import importlib
import inspect
import json
import platform
import shutil
import sys
from pathlib import Path


def inspect_backend():
    compiler = importlib.import_module('triton.backends.amd.compiler')
    options = compiler.HIPOptions
    source = Path(inspect.getfile(compiler))
    return {
        'source_file': str(source),
        'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'option_fields': [field.name for field in dataclasses.fields(options)],
        'HIPOptions_source': inspect.getsource(options),
        'parse_options_source': inspect.getsource(compiler.HIPBackend.parse_options),
    }


def collect():
    result = {
        'purpose': 'environment_inventory_only_not_kernel_acceptance',
        'python': sys.version,
        'platform': platform.platform(),
        'executables': {name: shutil.which(name) for name in
                        ('hipcc', 'clang++', 'rocminfo', 'rocm-smi', 'hy-smi')},
        'kernel_compiled': False,
        'inference_executed': False,
        'errors': {},
    }
    try:
        import torch
        result['torch'] = {
            'version': torch.__version__, 'hip': torch.version.hip,
            'cuda_available': torch.cuda.is_available(),
            'build_config': torch.__config__.show(),
        }
        if torch.cuda.is_available():
            result['torch']['device0'] = str(torch.cuda.get_device_properties(0))
    except Exception as error:
        result['errors']['torch'] = f'{type(error).__name__}: {error}'
    try:
        import triton
        result['triton'] = {'version': getattr(triton, '__version__', None),
                            'file': triton.__file__}
        result['triton']['backend'] = inspect_backend()
    except Exception as error:
        result['errors']['triton_backend'] = f'{type(error).__name__}: {error}'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True,
                        help='New JSON path; existing files are never overwritten')
    args = parser.parse_args()
    result = collect()
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, ensure_ascii=False)
        output.write('\n')
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f'Inventory saved to {args.output}; no kernel support certified.')


if __name__ == '__main__':
    main()
