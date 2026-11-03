"""Inspect the active HIP capture outside replay timing, without a profiler."""
import ctypes as C
from collections import Counter
from pathlib import Path


class DlInfo(C.Structure):
    _fields_ = [('filename', C.c_char_p), ('base', C.c_void_p),
                ('symbol', C.c_char_p), ('address', C.c_void_p)]


class CaptureNodes:
    def __init__(self):
        import torch
        # Resolve within PyTorch's loaded dependency tree. Other loaded libraries
        # and vendor-specific HIP filenames do not identify Torch's runtime.
        self.hip = C.CDLL(torch._C.__file__)
        dladdr = C.CDLL(None).dladdr
        dladdr.argtypes = [C.c_void_p, C.POINTER(DlInfo)]
        info = DlInfo()
        if dladdr(C.cast(self.hip.hipStreamGetCaptureInfo_v2, C.c_void_p), C.byref(info)) != 1:
            raise RuntimeError('Cannot identify the HIP capture API used by PyTorch')
        self.library = str(Path(info.filename.decode()).resolve())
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
