"""Unmodified conservative compiler gate from frozen residual experiment."""
import dataclasses
from collections.abc import Mapping
import re
from mlp_native_common import write,sha

def metadata_dict(metadata):
    """Convert metadata recursively, including a nested Triton GPUTarget."""
    if metadata is None or isinstance(metadata, (str, bool, int, float)):
        return metadata
    if dataclasses.is_dataclass(metadata):
        return metadata_dict(dataclasses.asdict(metadata))
    if callable(getattr(metadata, '_asdict', None)):
        return metadata_dict(dict(metadata._asdict()))
    if isinstance(metadata, Mapping):
        if not all(isinstance(key, str) for key in metadata):
            raise TypeError('Compiled metadata mapping requires string keys')
        return {key: metadata_dict(value) for key, value in metadata.items()}
    if isinstance(metadata, (list, tuple)):
        return [metadata_dict(value) for value in metadata]
    if hasattr(metadata, '__dict__'):
        return metadata_dict(dict(vars(metadata)))
    raise TypeError(f'Unsupported compiled metadata type: {type(metadata).__module__}.{type(metadata).__qualname__}')

def selected_add_dependencies(llvm, adds):
    """Permit bitcast/select and exact single-float-vector lane 0 conversions."""
    definitions = dict(re.findall(r'(?m)^\s*(%[\w.]+)\s*=\s*([^\n]+)', llvm))
    def depends(value, target, seen=None):
        if value == target:
            return True
        seen = set() if seen is None else seen
        if value in seen:
            return False
        seen = seen | {value}
        expression = definitions.get(value, '')
        extracted = re.match(r'extractelement\s+<1\s+x\s+float>\s+(%[\w.]+),\s+i(?:32|64)\s+0(?:,|\s|$)', expression)
        inserted = re.match(r'insertelement\s+<1\s+x\s+float>\s+poison,\s+float\s+(%[\w.]+),\s+i(?:32|64)\s+0(?:,|\s|$)', expression)
        if extracted or inserted:
            return depends((extracted or inserted).group(1), target, seen)
        if not re.match(r'(?:bitcast|select)\b', expression):
            return False
        return any(depends(v, target, seen) for v in re.findall(r'%[\w.]+', expression))
    if len(adds) != 2:
        return False
    intermediate = any(depends(v, adds[0][0]) for v in re.findall(r'%[\w.]+', adds[1][1]))
    stores = [line for line in llvm.splitlines() if re.search(r'\bstore\b|@llvm\.masked\.store', line)]
    output = any(depends(v, adds[1][0]) for line in stores for v in re.findall(r'%[\w.]+', line))
    return intermediate and output

def artifacts(compiled, out, variant='original'):
    folder = out / 'compiled'
    folder.mkdir()
    assembly = {}
    for key, value in compiled.asm.items():
        if isinstance(value, (bytes, str)):
            raw = value.encode() if isinstance(value, str) else value
            (folder / ('kernel.' + key)).write_bytes(raw)
            assembly[key] = raw.decode(errors='replace')
    metadata = compiled.metadata
    md = metadata_dict(metadata)
    if not isinstance(md, dict):
        raise TypeError('Top-level compiled metadata must describe named fields')
    write(folder / 'metadata.json', md)
    llvm, machine = assembly.get('llir', ''), assembly.get('amdgcn', '')
    # Conservative gate only: exact dependence and denorm mode still need human ISA review.
    relaxed = re.findall(r'\bfadd\s+(?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)\b[^\n]*', llvm)
    fp32_type = r'(?:float|<1\s+x\s+float>)'
    adds = re.findall(r'(%[\w.]+)\s*=\s*fadd\s+' + fp32_type + r'\s+([^\n]+)', llvm)
    dependent = len(adds) == 2 and bool(re.search(re.escape(adds[0][0]) + r'(?=[,\s]|$)', adds[1][1]))
    checks = {'llvm_present': bool(llvm), 'machine_present': bool(machine),
              'at_least_two_fp32_fadds': len(adds) >= 2,
              'exact_two_dependent_scalar_or_v1_fadds': dependent,
              'relaxed_add_absent': not relaxed,
              'at_least_two_machine_adds': len(re.findall(r'\bv_add_f32(?:_e(?:32|64))?\b', machine)) >= 2,
              'no_fp64_add': not re.search(r'\bfadd\s+double\b|\bv_add_f64\b', llvm + machine),
              'fusion_disabled': md.get('enable_fp_fusion') is False,
              'flush_denorm_disabled': md.get('allow_flush_denorm') is False,
              'reorder_disabled': md.get('reorder_instr') == 0}
    if variant == 'nan-right':
        del checks['exact_two_dependent_scalar_or_v1_fadds']
        checks.update({
            'two_fadds_connected_via_select_bitcast_v1_lane0_and_stored': selected_add_dependencies(llvm, adds),
            'two_selects_present': len(re.findall(r'\bselect\b', llvm)) >= 2,
            'two_nan_unsigned_checks': len(re.findall(r'\bicmp\s+ugt[^\n]*\b2139095040\b', llvm)) >= 2,
            'two_quiet_bit_ors': len(re.findall(r'\bor\b[^\n]*\b4194304\b', llvm)) >= 2})
    elif variant != 'original':
        raise ValueError('Unknown artifact variant')
    result = {'checks': checks, 'passed': all(checks.values()),
              'variant': variant,
              'note': 'Not formal equivalence; inspect dependent adds and denorm mode in target ISA.',
              'files_sha256': {p.name: sha(p) for p in folder.iterdir()}}
    write(folder / 'gate.json', result)
    return result
