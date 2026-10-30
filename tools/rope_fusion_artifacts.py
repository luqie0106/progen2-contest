"""Save and conservatively inspect a compiled RoPE kernel, outside model timing."""
import dataclasses
import hashlib
import json
from pathlib import Path
import re


def check_artifacts(asm, metadata):
    """This gate complements tensor checks; it is not a formal equivalence proof."""
    llvm = asm.get('llir', '')
    machine = asm.get('amdgcn', '')
    if isinstance(llvm, bytes):
        llvm = llvm.decode()
    if isinstance(machine, bytes):
        machine = machine.decode()
    # Reject contraction and relaxed arithmetic rather than certifying by a flag.
    relaxed = re.findall(r'\b(?:fmul|fadd|fsub|fneg)\s+[^\n]*\b(?:fast|contract|reassoc|nsz|afn|arcp|nnan|ninf)\b[^\n]*', llvm)
    fused_ir = re.findall(r'[^\n]*llvm\.(?:fma|fmuladd)[^\n]*', llvm)
    fused_machine = re.findall(r'^.*\bv_(?:(?:pk|dual)_)?(?:fma\w*|mad\w*)_f32(?:_e(?:32|64))?\b.*$', machine, re.M)
    sub_machine = re.findall(r'^.*\bv_(?:(?:pk|dual)_)?sub\w*_f32(?:_e(?:32|64))?\b.*$', machine, re.M)
    checks = {
        'llvm_present': bool(llvm), 'machine_present': bool(machine),
        'fp_fusion_disabled': metadata.get('enable_fp_fusion') is False,
        'flush_denorm_disabled': metadata.get('allow_flush_denorm') is False,
        'instruction_reorder_disabled': metadata.get('reorder_instr') == 0,
        'llvm_separate_muls': len(re.findall(r'\bfmul\b', llvm)) >= 2,
        'llvm_add_present': bool(re.search(r'\bfadd\b', llvm)),
        'llvm_sub_absent': not bool(re.search(r'\bfsub\b', llvm)),
        'llvm_relaxed_flags_absent': not relaxed,
        'llvm_fused_intrinsics_absent': not fused_ir,
        'machine_fused_fp32_absent': not fused_machine,
        'machine_sub_fp32_absent': not sub_machine,
    }
    return {'purpose': 'conservative_static_gate_not_formal_equivalence_proof',
            'checks': checks, 'passed': all(checks.values()),
            'relaxed_lines': relaxed, 'fused_ir_lines': fused_ir,
            'fused_machine_lines': fused_machine, 'sub_machine_lines': sub_machine,
            'review_note': 'Also inspect negative partner/sign path, denorm mode and tensor bit patterns.'}


def save_compiled(compiled, directory):
    directory = Path(directory)
    directory.mkdir()
    metadata = compiled.metadata
    if dataclasses.is_dataclass(metadata):
        metadata = dataclasses.asdict(metadata)
    elif hasattr(metadata, '_asdict'):
        metadata = metadata._asdict()
    else:
        metadata = vars(metadata)
    (directory / 'metadata.json').write_text(json.dumps(metadata, indent=2, default=str) + '\n')
    hashes = {}
    for name, content in compiled.asm.items():
        if isinstance(content, (str, bytes)):
            blob = content.encode() if isinstance(content, str) else content
            filename = f'kernel.{name}'
            (directory / filename).write_bytes(blob)
            hashes[filename] = hashlib.sha256(blob).hexdigest()
    assessment = check_artifacts(compiled.asm, metadata)
    assessment['files_sha256'] = hashes
    (directory / 'assessment.json').write_text(json.dumps(assessment, indent=2) + '\n')
    if not assessment['passed']:
        raise AssertionError(f'Compiled arithmetic gate failed; inspect {directory}/assessment.json')
    return assessment
