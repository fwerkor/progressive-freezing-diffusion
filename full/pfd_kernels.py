"""Fuse split-half RoPE, grouped-head expansion and static-cache writes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(A, B, D, C, S, P, Q, K, V, L: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    j = tl.arange(0, 64)
    dest = tl.load(P + i)
    ch = i * 64 + j
    c = tl.load(C + ch).to(tl.float32)
    s = tl.load(S + ch).to(tl.float32)
    for b in tl.static_range(2):
        src = (i * 9 + h) * 64 if b == 0 else (i * 3 + h // 3) * 64
        ptr = A if b == 0 else B
        a = tl.load(ptr + src + j).to(tl.float32)
        other = tl.load(ptr + src + (j ^ 32)).to(tl.float32)
        # Round both factors like the BF16 multiply kernels in HF RoPE.
        u = (a * c).to(tl.bfloat16)
        v = (tl.where(j < 32, -other, other) * s).to(tl.bfloat16)
        z = u.to(tl.float32) + v.to(tl.float32)
        if b == 0:
            tl.store(Q + i * 576 + h * 64 + j, z)
        else:
            tl.store(K + (h * L + dest) * 64 + j, z)
    value = tl.load(D + (i * 3 + h // 3) * 64 + j)
    tl.store(V + (h * L + dest) * 64 + j, value)


def rotate(a, b, d, cos, sin, pos, k, v):
    n = pos.numel()
    q = torch.empty((1, n, 9, 64), device=a.device, dtype=a.dtype)
    _rotate[(n, 9)](
        a, b, d, cos, sin, pos, q, k, v, k.shape[2], num_warps=2, enable_fp_fusion=False
    )
    return q.transpose(1, 2)


@triton.jit
def _norm(X, W, Y, EPS: tl.constexpr, SINGLE: tl.constexpr):
    i = tl.program_id(0)
    lane = tl.arange(0, 32)
    # Match the vector-of-four CUDA mean reduction used here by PyTorch.
    if SINGLE:
        # A one-row GEMV has 128 reduction lanes, then folds 128 -> 64 -> 32.
        left = tl.full((32,), 0.0, tl.float32)
        right = tl.full((32,), 0.0, tl.float32)
        for group in tl.static_range(4):
            acc = tl.full((32,), 0.0, tl.float32)
            for column in tl.static_range(4):
                j = group * 128 + lane * 4 + column
                x = tl.load(X + j).to(tl.float32)
                term = x * x
                if group == 0:
                    y = tl.load(X + j + 512, j < 64, 0.0).to(tl.float32)
                    term = term + y * y
                acc = acc + term
            if group == 0 or group == 2:
                left = left + acc
            else:
                right = right + acc
        total = left + right
    else:
        total = tl.full((32,), 0.0, tl.float32)
        for column in tl.static_range(4):
            acc = tl.full((32,), 0.0, tl.float32)
            for group in tl.static_range(5):
                j = group * 128 + lane * 4 + column
                x = tl.load(X + i * 576 + j, j < 576, 0.0).to(tl.float32)
                acc = acc + x * x
            total = total + acc
    inv = tl.rsqrt(tl.sum(total, axis=0) * (1.0 / 576.0) + EPS)
    j = tl.arange(0, 1024)
    valid = j < 576
    x = tl.load(X + i * 576 + j, valid, 0.0).to(tl.float32)
    weight = tl.load(W + j, valid, 0.0).to(tl.float32)
    z = (x * inv).to(tl.bfloat16)
    tl.store(Y + i * 576 + j, z.to(tl.float32) * weight, valid)


def norm(x, layer):
    y = torch.empty_like(x)
    _norm[(x.shape[1],)](
        x,
        layer.weight,
        y,
        layer.variance_epsilon,
        x.shape[1] == 1,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return y
