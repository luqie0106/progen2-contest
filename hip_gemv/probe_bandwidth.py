"""Diagnostic: device read-bandwidth ceiling for 27 per-layer weight-sized buffers, 27-launch Graph
sweeps (same structure as the GEMV probes). Compare with the tiled GEMV GB/s; not Token evidence."""
import ctypes
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# role: bytes per layer (Joined 10752x1536 fp16; out_proj+fc_out 1536x7680 fp16; KV B8 len160 fp32)
SIZES = dict(joined=10752 * 1536 * 2, outfc=1536 * 7680 * 2, kv_b8_len160=8 * 16 * 160 * 96 * 4 * 2)


def main(out):
    import torch
    from hip_gemv.probe import sweep_time
    from hip_gemv.runtime import library

    device, layers = 'cuda:0', 27
    lib = library()
    fn = ctypes.CDLL(lib['path']).w16_stream_read
    fn.argtypes = [ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    props = torch.cuda.get_device_properties(0)
    cus = props.multi_processor_count
    result = dict(device=props.name, cus=cus, so=dict(path=lib['path'], sha256=lib['sha256']), rows={})
    sink = torch.zeros(1 << 16, dtype=torch.int32, device=device)
    for role, size in SIZES.items():
        bufs = [torch.randint(0, 1 << 15, (size // 2,), dtype=torch.int16, device=device) for _ in range(layers)]
        row = {}
        for blocks_per_cu in (2, 4, 8, 16):
            for unroll in (1, 2, 4, 8):
                blocks = cus * blocks_per_cu

                def sweep():
                    stream = torch.cuda.current_stream().cuda_stream
                    for b in bufs:
                        status = fn(b.data_ptr(), size, blocks, unroll, sink.data_ptr(), stream)
                        if status:
                            raise RuntimeError('stream_read status %d' % status)
                ms = sweep_time(torch, sweep)
                row['b%d_u%d' % (blocks_per_cu, unroll)] = dict(ms=ms, gb_s=layers * size / ms / 1e6)
        best = max(row, key=lambda k: row[k]['gb_s'])
        result['rows'][role] = dict(bytes_per_layer=size, best=best, best_gb_s=row[best]['gb_s'], configs=row)
        print(role, 'MB/layer %.1f' % (size / 1e6), best, '%.0f GB/s' % row[best]['gb_s'], flush=True)
        del bufs
    out.write_text(json.dumps(result, indent=1))
    out.chmod(0o777)
    print('PROBE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(Path(sys.argv[1]))
