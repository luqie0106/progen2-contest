"""DIAGNOSTIC ONLY: original arithmetic plus named stores; not an integration."""
import torch
import triton
import triton.language as tl

@triton.jit
def _prefill_capture(Q, K, V, O, qs0: tl.constexpr, qs1: tl.constexpr, qs2: tl.constexpr, qs3: tl.constexpr, ks0: tl.constexpr, ks1: tl.constexpr, ks2: tl.constexpr, ks3: tl.constexpr, vs0: tl.constexpr, vs1: tl.constexpr, vs2: tl.constexpr, vs3: tl.constexpr, H: tl.constexpr, L: tl.constexpr, SCALE: tl.constexpr, CAUSAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, DP: tl.constexpr, CAP_U, CAP_S, CAP_M, CAP_E, CAP_L, CAP_N, CAP_A):
    block = tl.program_id(0)
    bh = tl.program_id(1)
    batch, head = (bh // H, bh % H)
    rows = block * BM + tl.arange(0, BM)
    dims = tl.arange(0, DP)
    columns = tl.arange(0, BN)
    q = tl.load(Q + batch * qs0 + head * qs1 + rows[:, None] * qs2 + dims[None, :] * qs3, (rows[:, None] < L) & (dims[None, :] < 96), 0.0)
    maximum = tl.full((BM,), -float('inf'), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, DP), tl.float32)
    end = L
    if CAUSAL:
        end = tl.minimum(L, (block + 1) * BM)
    _capture_predicate = (bh == 10) & (block == 0)
    _capture_rows = tl.arange(0, BM)
    _capture_offsets = _capture_rows[:, None] * BN + columns[None, :]
    _capture_wide_offsets = _capture_rows[:, None] * DP + dims[None, :]
    for start in range(0, end, BN):
        keys = start + columns
        k = tl.load(K + batch * ks0 + head * ks1 + dims[:, None] * ks3 + keys[None, :] * ks2, (dims[:, None] < 96) & (keys[None, :] < L), 0.0)
        _capture_raw = tl.dot(q, k, input_precision='ieee', out_dtype=tl.float32)
        scores = _capture_raw * SCALE
        tl.store(CAP_U + _capture_offsets, _capture_raw, _capture_predicate)
        valid = (keys[None, :] < L) & (rows[:, None] < L)
        if CAUSAL:
            valid = valid & (keys[None, :] <= rows[:, None])
        scores = tl.where(valid, scores, -float('inf'))
        tl.store(CAP_S + _capture_offsets, scores, _capture_predicate)
        next_max = tl.maximum(maximum, tl.max(scores, axis=1))
        next_max = tl.where(rows < L, next_max, 0.0)
        tl.store(CAP_M + _capture_rows, next_max, _capture_predicate)
        probabilities = tl.exp(scores - next_max[:, None])
        tl.store(CAP_E + _capture_offsets, probabilities, _capture_predicate)
        alpha = tl.exp(maximum - next_max)
        tl.store(CAP_A + _capture_rows, alpha, _capture_predicate)
        v = tl.load(V + batch * vs0 + head * vs1 + keys[:, None] * vs2 + dims[None, :] * vs3, (keys[:, None] < L) & (dims[None, :] < 96), 0.0)
        acc = acc * alpha[:, None]
        acc += tl.dot(probabilities, v, input_precision='ieee', out_dtype=tl.float32)
        denominator = denominator * alpha + tl.sum(probabilities, axis=1)
        maximum = next_max
    tl.store(CAP_L + _capture_rows, denominator, _capture_predicate)
    tl.store(CAP_N + _capture_wide_offsets, acc, _capture_predicate)
    result = acc / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(O + bh * L * 96 + rows[:, None] * 96 + dims[None, :], result, (rows[:, None] < L) & (dims[None, :] < 96))

@triton.jit
def _tree_qk(Q, K, U, S,
             qh: tl.constexpr, qm: tl.constexpr, qd: tl.constexpr,
             kh: tl.constexpr, kn: tl.constexpr, kd: tl.constexpr,
             SCALE: tl.constexpr):
    dims = tl.arange(0, 128)
    keys = tl.arange(0, 32)
    k = tl.load(K + 10 * kh + keys[:, None] * kn + dims[None, :] * kd,
                dims[None, :] < 96, 0.0)
    for row in range(0, 16):
        q = tl.load(Q + 10 * qh + row * qm + dims * qd, dims < 96, 0.0)
        raw = tl.sum(k * q[None, :], axis=1)
        tl.store(U + row * 32 + keys, raw)
        tl.store(S + row * 32 + keys, raw * SCALE)


OPTIONS = dict(num_warps=4, num_stages=1, enable_fp_fusion=False,
               allow_flush_denorm=False, reorder_instr=0)


def launch_capture(q, k, v, out, captures, scale):
    assert tuple(q.shape) == tuple(k.shape) == tuple(v.shape) == (1, 16, 32, 96)
    return _prefill_capture[(2, 16)](
        q, k, v, out, *q.stride(), *k.stride(), *v.stride(),
        16, 32, scale, False, 16, 32, 128,
        *(captures[name] for name in ('U', 'S', 'M', 'E', 'L', 'N', 'A')), **OPTIONS)


def launch_tree(q, k, raw, scores, scale):
    assert tuple(raw.shape) == tuple(scores.shape) == (16, 32)
    return _tree_qk[(1,)](q, k, raw, scores, q.stride(1), q.stride(2), q.stride(3),
                          k.stride(1), k.stride(2), k.stride(3), scale, **OPTIONS)
