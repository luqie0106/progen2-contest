"""Synthetic bitwise checks only: varied inputs, shapes and pointer offsets."""
from functools import partial
import math

from residual_add_experiment.common import compare, sha, tensor_info, write

SHAPES = [(1, 1, 1536), (8, 1, 1536), (1, 32, 1536)]
OFFSETS = [(0, 0, 0), (1, 1, 1), (1, 2, 3), (3, 5, 7), (4, 8, 12)]
FAMILIES = ['random_bits', 'finite_bits', 'nan_payloads', 'extreme_pairs']
CANARY = 0x4a55aa55


def generate_bits(torch, count, family, seed):
    generator = torch.Generator(device='cpu').manual_seed(seed)
    values = [torch.randint(-2**31, 2**31, (count,), dtype=torch.int32, generator=generator)
              .to(torch.int64) & 0xffffffff for _ in range(3)]
    if family == 'finite_bits':
        values = [torch.where((v & 0x7f800000) == 0x7f800000, v & 0x807fffff, v) for v in values]
    elif family == 'nan_payloads':
        values = [(v & 0x807fffff) | 0x7f800000 for v in values]
        values = [torch.where((v & 0x007fffff) == 0, v | 1, v) for v in values]
    elif family == 'extreme_pairs':
        pattern = torch.tensor([0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x807fffff,
                                0x00800000, 0x80800000, 0x7f7fffff, 0xff7fffff,
                                0x4b800000, 0xcb800000, 0x3f800000, 0xbf800000,
                                0x7f800000, 0xff800000, 0x7fc04567, 0xff801234], dtype=torch.int64)
        a = pattern.repeat((count + len(pattern) - 1) // len(pattern))[:count]
        m = torch.where(torch.arange(count) % 2 == 0, a, a ^ 0x80000000)
        values = [a, m, a.roll(7)]
    elif family != 'random_bits':
        raise ValueError('Unknown extended family')
    return tuple(v.to(torch.int32) for v in values)


def guarded_inputs(torch, bits, shape, offsets, device):
    n = math.prod(shape)
    tensors, bases = [], []
    for data, offset in zip(bits, offsets):
        if len(data) != n:
            raise ValueError('Input length mismatch')
        base = torch.full((n + offset + 16,), CANARY, dtype=torch.int32)
        base[offset:offset + n] = data
        base = base.to(device)
        tensors.append(base.view(torch.float32)[offset:offset + n].reshape(shape))
        bases.append(base)
    return tuple(tensors), bases


def run(args, torch, result, save_artifacts):
    from residual_add_experiment.kernel import launch as base_launch
    launch = partial(base_launch, variant='nan-right')
    result.update(variant='nan-right', seed=args.seed, repeats=args.repeats, cases=[], expected_cases=60,
                  scope='Synthetic numerical checks only; no model, timing, token or integration acceptance')
    manifest = []
    with torch.inference_mode():
        for shape_index, shape in enumerate(SHAPES):
            for family_index, family in enumerate(FAMILIES):
                seed = args.seed + shape_index * 100 + family_index
                bits = generate_bits(torch, math.prod(shape), family, seed)
                for offsets in OFFSETS:
                    index = len(result['cases'])
                    case_dir = args.out / f'case-{index:03d}'
                    case_dir.mkdir()
                    inputs, bases = guarded_inputs(torch, bits, shape, offsets, args.device)
                    before = [b.cpu().clone() for b in bases]
                    # Preserve input storage and layout in a trusted locally produced torch file.
                    torch.save({'a': inputs[0], 'm': inputs[1], 'x': inputs[2]}, case_dir / 'inputs.pt')
                    input_hash = sha(case_dir / 'inputs.pt')
                    a, m, x = inputs
                    t = a + m
                    reference = t + x
                    candidate, compiled = launch(a, m, x)
                    metrics = compare(candidate, reference)
                    for sample in metrics['mismatch_examples']:
                        i = sample['flat_index']
                        sample['input_bits_a_m_x'] = [f'{int(v[i]) & 0xffffffff:08x}' for v in bits]
                    repeated = []
                    for _ in range(args.repeats - 1):
                        rt = a + m
                        ry = rt + x
                        cy, _ = launch(a, m, x)
                        repeated.append({'native_t': compare(rt, t), 'native_y': compare(ry, reference),
                                         'candidate_y': compare(cy, candidate)})
                    unchanged = [bool(torch.equal(base.cpu(), expected)) for base, expected in zip(bases, before)]
                    torch.save({'native_t_bits': t.cpu().contiguous().view(torch.int32),
                                'native_y_bits': reference.cpu().contiguous().view(torch.int32),
                                'candidate_y_bits': candidate.cpu().contiguous().view(torch.int32)}, case_dir / 'outputs.pt')
                    artifact = save_artifacts(compiled, case_dir)
                    row = {'case': index, 'shape': list(shape), 'family': family, 'seed': seed,
                           'requested_offsets': list(offsets), 'inputs': [tensor_info(v) for v in inputs],
                           'inputs_sha256': input_hash, 'outputs_sha256': sha(case_dir / 'outputs.pt'),
                           'numeric': metrics, 'repeat_checks': repeated, 'storage_unchanged': unchanged,
                           'artifact_gate': artifact}
                    row['passed'] = (metrics['bitwise_equal'] and all(unchanged) and artifact['passed'] and
                                     all(v['bitwise_equal'] for repeat in repeated for v in repeat.values()))
                    result['cases'].append(row)
                    write(case_dir / 'case.json', row)
                    for path in case_dir.rglob('*'):
                        if path.is_file():
                            manifest.append({'path': str(path.relative_to(args.out)).replace('\\', '/'), 'sha256': sha(path)})
                    write(args.out / 'files.json', manifest)
                    # Save partial summaries without pretending the whole run completed.
                    write(args.out / 'partial.json', result)
                    if not row['passed']:
                        raise RuntimeError(f'Extended case {index} failed; stop before any timing')
    result['files_manifest_sha256'] = sha(args.out / 'files.json')
    result['passed_cases'] = sum(c['passed'] for c in result['cases'])
    result['decision'] = 'NEED MORE EVIDENCE: extended checks passed; real-input and performance acceptance pending'
