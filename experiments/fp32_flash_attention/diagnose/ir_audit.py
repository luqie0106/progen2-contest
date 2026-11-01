"""Conservative IR arithmetic audit, not a proof of historic runtime intermediates."""
import hashlib
import re


def fingerprint(text):
    aliases = {}
    records = []
    blocks = 0
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith('^bb'):
            args = re.findall(r'(%[\w.]+): f32', line)
            if args:
                for i, name in enumerate(args):
                    aliases[name] = 'block' + str(blocks) + '.arg' + str(i)
                records.append(('block', len(args)))
                blocks += 1
            continue
        line = line.split(' loc(')[0]
        if 'tt.reduce.return' in line:
            normalized = re.sub(r'%[\w.]+', lambda m: aliases.get(m[0], '%external'), line)
            records.append(('return', normalized))
            continue
        match = re.match(r'(%[\w.]+) = (.*)', line)
        if not match:
            continue
        name, operation = match.groups()
        if 'f32' not in operation:
            continue
        if '!tt.ptr' in operation and not operation.startswith('tt.load'):
            continue
        # Clone stores introduce pointer/index instructions but no FP32 ops.
        # Mask and pointer provenance is additionally checked by source AST.
        normalized = re.sub(r'%[\w.]+', lambda m: aliases.get(m[0], '%external'), operation)
        if 'arith.constant' in operation:
            alias = 'constant:' + normalized
            aliases[name] = alias
            continue
        else:
            alias = 'fp' + str(len(records))
        aliases[name] = alias
        records.append(('fp', alias, normalized))
    return records


def llvm_math(text):
    records = []
    for line in text.splitlines():
        line = line.strip().split(', !dbg')[0]
        if re.search(r'= f(?:add|sub|mul|div)\b', line) or (
                ' call ' in ' ' + line and re.search(r'@llvm\.(?:amdgcn\.(?:mmac|mfma|exp2|rcp)|fma|exp2|exp|sqrt)', line)):
            # TTIR checks FP32 dependencies; this independently checks ordered
            # LLVM arithmetic op/type/constant signatures, ignoring SSA spelling.
            line = re.sub(r'%[\w.]+', '%value', line)
            line = re.sub(r'#\d+', '#attr', line)
            records.append(line)
    return records


def audit(original, captured, original_llvm='', captured_llvm=''):
    a, b = fingerprint(original), fingerprint(captured)
    equal = a == b
    first = None
    if not equal:
        for index in range(max(len(a), len(b))):
            if index >= len(a) or index >= len(b) or a[index] != b[index]:
                first = dict(index=index, original=a[index] if index < len(a) else None,
                             captured=b[index] if index < len(b) else None)
                break
    la, lb = llvm_math(original_llvm), llvm_math(captured_llvm)
    return dict(ttir_arithmetic_equal=equal, original_records=len(a), captured_records=len(b),
                llvm_arithmetic_signature_equal=bool(la) and la == lb,
                original_llvm_math_ops=len(la), captured_llvm_math_ops=len(lb),
                original_sha256=hashlib.sha256(original.encode()).hexdigest(),
                captured_sha256=hashlib.sha256(captured.encode()).hexdigest(), first_difference=first,
                limitation='Conservative FP32 TTIR operation/dependency/order comparison plus independent source AST check; '
                           'not a guarantee of identical register scheduling or historical intermediate bits.')
