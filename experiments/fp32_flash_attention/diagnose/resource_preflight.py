"""Resource-only prefix of frozen probe_layout.preflight.

Standalone saved-input diagnosis does not import live integration/model files.
Their former hash requirement does not belong to this resource gate. Frozen
bundle/sample and installed-source identities are checked separately by runner.
The body is AST-identical to the original resource prefix; checked by check_host.
"""
import os
from pathlib import Path
import re
from probe_layout import command, write, scan_device_handles

def preflight_resources(repo, out):
    probes = [command(['git', 'status', '--porcelain=v1', '--untracked-files=all'], repo), command(['git', 'rev-parse', 'HEAD'], repo), command(['git', 'branch', '--show-current'], repo), command(['ps', '-eo', 'pid=,ppid=,args='], repo), command(['rocm-smi'], repo)]
    write(out, 'preflight.json', probes)
    if any((p.get('returncode') != 0 for p in probes)):
        raise RuntimeError('INCOMPLETE: a read-only preflight command failed')
    processes = {}
    for line in probes[3]['stdout'].splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) == 3:
            processes[int(fields[0])] = (int(fields[1]), fields[2])
    ancestors = {os.getpid()}
    pid = os.getpid()
    while pid in processes and processes[pid][0] not in ancestors:
        pid = processes[pid][0]
        ancestors.add(pid)
    busy = [dict(pid=pid, args=args) for pid, (_, args) in processes.items() if pid not in ancestors and re.search('python|benchmark|profiler|profile_inference|abba|rocprof|hipcc', args, re.I)]
    if busy:
        write(out, 'busy.json', busy)
        raise RuntimeError('INCOMPLETE: other compute-capable processes found; no GPU work started')
    text = probes[4]['stdout']
    header = next((line.split() for line in text.splitlines() if 'HCU%' in line), None)
    rows = [line.split() for line in text.splitlines() if re.match('^\\s*\\d+\\s', line)]
    if not header or not rows:
        raise RuntimeError('INCOMPLETE: unable to parse vendor device utilization')
    index = header.index('HCU%')
    if any((len(row) <= index or float(row[index].rstrip('%')) != 0 for row in rows)):
        raise RuntimeError('INCOMPLETE: device utilization is nonzero')
    ownership = scan_device_handles()
    ownership['node_inventory'] = {str(p): p.exists() for p in [Path('/dev/kfd'), Path('/dev/dri'), Path('/dev/hcu'), Path('/dev/dcu')]}
    write(out, 'device_ownership.json', ownership)
    if ownership['errors'] or ownership['blockers']:
        raise RuntimeError('INCOMPLETE: GPU/unknown character-device handles or unreadable process handles found')
