"""Validated gfx936 counter layout and strict, offline traffic accounting."""
from contextlib import contextmanager
import csv
import ctypes
from decimal import Decimal
import os
from pathlib import Path

GROUPS = ('baseline', 'sdpa', 'compile', 'combined')
EVENTS = {
    'read': ('TCC_EA_RDREQ', 'TCC_EA_RDREQ_32B',
             'TCC_EA1_RDREQ', 'TCC_EA1_RDREQ_32B'),
    'write': ('TCC_EA_WRREQ', 'TCC_EA_WRREQ_64B',
              'TCC_EA1_WRREQ', 'TCC_EA1_WRREQ_64B'),
}
LIBRARY = '/opt/dtk/rocprofiler/lib/librocprofiler64.so.1.0.0'


def configuration(group):
    if group not in GROUPS:
        raise ValueError(group)
    return dict(submission='baseline' if group == 'baseline' else 'sdpa_compile',
                attention_backend='sdpa-auto' if group in ('sdpa', 'combined') else 'original',
                compile_scope='compile-mlp' if group in ('compile', 'combined') else 'original',
                mode='default', dynamic='auto', qkv_layout='native')


def counter_names(kind):
    return [f'{event}[{i}]' for event in EVENTS[kind] for i in range(32)]


class CaptureGate:
    """Use the same loaded v1 library validated on the server, without fallback."""
    def __init__(self, library=LIBRARY):
        self.library = ctypes.CDLL(library, mode=os.RTLD_NOLOAD | os.RTLD_LOCAL)
        self.switches = []
        for name in ('rocprofiler_start_queue_callbacks', 'rocprofiler_stop_queue_callbacks'):
            fn = getattr(self.library, name)
            fn.argtypes = []
            fn.restype = ctypes.c_uint32

    def switch(self, enabled):
        fn = (self.library.rocprofiler_start_queue_callbacks if enabled
              else self.library.rocprofiler_stop_queue_callbacks)
        status = int(fn())
        self.switches.append(dict(enabled=enabled, status=status))
        if status != 0:
            raise RuntimeError(f'rocprofiler capture switch failed: {status}')

    @contextmanager
    def capture(self, synchronize):
        synchronize()
        self.switch(True)
        try:
            yield
        finally:
            try:
                synchronize()
            finally:
                self.switch(False)


def count(value):
    number = Decimal(value)
    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        raise ValueError(f'Invalid hardware count: {value!r}')
    return int(number)


class CounterRelationError(ValueError):
    def __init__(self, pairs):
        super().__init__('Sized requests exceed total requests')
        self.pairs = pairs


def traffic_bytes(row, kind):
    totals = [sum(count(row[f'{event}[{i}]']) for i in range(32)) for event in EVENTS[kind]]
    invalid = [dict(total_event=EVENTS[kind][index], sized_event=EVENTS[kind][index + 1],
                    requests=totals[index], sized_requests=totals[index + 1])
               for index in (0, 2) if totals[index + 1] > totals[index]]
    if invalid:
        raise CounterRelationError(invalid)
    total = 0
    for requests, sized_requests in zip(totals[::2], totals[1::2]):
        if kind == 'read':
            total += sized_requests * 32 + (requests - sized_requests) * 64
        else:
            total += (requests - sized_requests) * 32 + sized_requests * 64
    return total


def summarize_csv(path, kind):
    """Per-dispatch counter bytes only: no memcpy bytes or module attribution."""
    grouped = {}
    devices = set()
    dispatches = set()
    invalid = []
    duration_ns = 0
    invalid_duration_ns = 0
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'Index', 'KernelName', 'gpu-id', 'BeginNs', 'EndNs', *counter_names(kind)}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'Missing counter/identity columns: {sorted(missing)}')
        for row in reader:
            key = (row['gpu-id'], row['Index'])
            if key in dispatches:
                raise ValueError(f'Duplicate dispatch: {key}')
            dispatches.add(key)
            devices.add(row['gpu-id'])
            if not row['KernelName']:
                raise ValueError('Empty KernelName')
            begin, end = count(row['BeginNs']), count(row['EndNs'])
            if end < begin:
                raise ValueError('Kernel end precedes begin')
            item = grouped.setdefault(row['KernelName'], dict(kernel=row['KernelName'], calls=0,
                                                             bytes=0, known_bytes=0, valid_calls=0,
                                                             invalid_calls=0, counter_duration_ns=0))
            item['calls'] += 1
            item['counter_duration_ns'] += end - begin
            duration_ns += end - begin
            try:
                traffic = traffic_bytes(row, kind)
            except CounterRelationError as exc:
                # Preserve all counters. Do not clamp, estimate, or silently drop this dispatch.
                invalid.append(dict(index=row['Index'], gpu_id=row['gpu-id'], kernel=row['KernelName'],
                                    pairs=exc.pairs, raw_counters={name: row[name] for name in counter_names(kind)}))
                item['invalid_calls'] += 1
                invalid_duration_ns += end - begin
            else:
                item['known_bytes'] += traffic
                item['valid_calls'] += 1
    if not dispatches or len(devices) != 1:
        raise ValueError(f'Expected kernels on exactly one GPU, got {len(dispatches)} rows / {devices}')
    kernels = sorted(grouped.values(), key=lambda item: item['known_bytes'], reverse=True)
    for item in kernels:
        item['bytes'] = None if item['invalid_calls'] else item['known_bytes']
    known = sum(item['known_bytes'] for item in kernels)
    if known == 0 and not invalid:
        raise ValueError('All traffic counters are zero')
    return dict(direction=kind, gpu_id=next(iter(devices)), kernel_dispatches=len(dispatches),
                status='partial' if invalid else 'complete',
                bytes=None if invalid else known, known_bytes=known, invalid_dispatches=invalid,
                valid_kernel_dispatches=len(dispatches) - len(invalid),
                invalid_kernel_dispatches=len(invalid),
                valid_dispatch_fraction=(len(dispatches) - len(invalid)) / len(dispatches),
                valid_counter_duration_fraction=(1 - invalid_duration_ns / duration_ns) if duration_ns else None,
                kernels=kernels,
                semantics='EA0+EA1 requests, all 32 TCC instances; per-kernel counter traffic. '
                          'Excludes separately executed DMA/memcpy traffic; not complete process HBM bytes. '
                          'Counter-instrumented durations are not Benchmark timing or a bandwidth estimate.')
