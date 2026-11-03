"""Inspect the active HIP capture outside replay timing, without a profiler."""
import ctypes as C
from collections import Counter
from pathlib import Path


class CaptureNodes:
    def __init__(self):
        paths = {line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                 if 'libamdhip64.so' in line and line.split()[-1].startswith('/')}
        if len(paths) != 1:
            raise RuntimeError('Expected one actually loaded HIP runtime')
        self.library = str(next(iter(paths)))
        self.hip = C.CDLL(self.library)
        pointer = C.c_void_p
        self.hip.hipStreamGetCaptureInfo_v2.argtypes = [
            pointer, C.POINTER(C.c_int), C.POINTER(C.c_ulonglong),
            C.POINTER(pointer), C.POINTER(C.POINTER(pointer)), C.POINTER(C.c_size_t)]
        self.hip.hipGraphGetNodes.argtypes = [pointer, C.POINTER(pointer), C.POINTER(C.c_size_t)]
        self.hip.hipGraphNodeGetType.argtypes = [pointer, C.POINTER(C.c_int)]

    def call(self, name, *args):
        code = getattr(self.hip, name)(*args)
        if code:
            raise RuntimeError(f'{name} failed with HIP code {code}')

    def snapshot(self, stream):
        status, capture_id, graph = C.c_int(), C.c_ulonglong(), C.c_void_p()
        dependencies, count = C.POINTER(C.c_void_p)(), C.c_size_t()
        self.call('hipStreamGetCaptureInfo_v2', C.c_void_p(stream.cuda_stream),
                  C.byref(status), C.byref(capture_id), C.byref(graph),
                  C.byref(dependencies), C.byref(count))
        if status.value != 1 or not graph.value:
            raise RuntimeError('Expected active HIP capture')
        self.call('hipGraphGetNodes', graph, None, C.byref(count))
        nodes = (C.c_void_p * count.value)()
        self.call('hipGraphGetNodes', graph, nodes, C.byref(count))
        types = []
        for node in nodes[:count.value]:
            kind = C.c_int()
            self.call('hipGraphNodeGetType', node, C.byref(kind))
            types.append(kind.value)
        return dict(total=count.value, node_types=types,
                    type_counts=dict(Counter(str(kind) for kind in types)),
                    kernels=types.count(0), memcpy=types.count(1),
                    child_graphs=types.count(4))
