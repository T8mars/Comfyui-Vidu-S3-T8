"""Groupwise W8A8 linear projection with INT32 dots and FP32 accumulation."""

import torch
import triton
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice

from ...placement import active


@triton.jit
def maximum_with_nan(left, right):
    return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def quantize_groups(
    X, QUANTIZED, SCALES,
    M: tl.constexpr, K: tl.constexpr, GROUPS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    group = tl.program_id(1).to(tl.int64)
    lanes = tl.arange(0, BLOCK_K)
    columns = group * GROUP_SIZE + lanes
    valid = (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE)
    offsets = rows[:, None] * K + columns[None, :]
    values = tl.load(X + offsets, valid, other=0).to(tl.float32)
    amax = tl.reduce(tl.abs(values), axis=1, combine_fn=maximum_with_nan)
    scale = tl.maximum(amax, 1.0e-6, propagate_nan=tl.PropagateNan.ALL) * (1.0 / 127.0)
    quantized = libdevice.nearbyint(tl.div_rn(values, scale[:, None]))
    quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
    tl.store(QUANTIZED + offsets, quantized, valid)
    tl.store(SCALES + rows * GROUPS + group, scale, rows < M)


@triton.jit
def grouped_matmul(
    QUANTIZED, ACT_SCALES, WEIGHT, WEIGHT_SCALES, OUTPUT,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    GROUPS: tl.constexpr, GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BITS: tl.constexpr = 8,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    columns = tl.program_id(1).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    lanes = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for group in range(GROUPS):
        k = group * GROUP_SIZE + lanes
        a = tl.load(QUANTIZED + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (lanes[None, :] < GROUP_SIZE), other=0)
        if BITS == 8:
            b = tl.load(WEIGHT + columns[None, :] * K + k[:, None],
                        (columns[None, :] < N) & (lanes[:, None] < GROUP_SIZE), other=0)
        else:
            # Planar packing within each group keeps neighboring loads contiguous.
            base = (columns[None, :] * GROUPS + group) * (GROUP_SIZE * BITS // 8)
            valid = (columns[None, :] < N) & (lanes[:, None] < GROUP_SIZE)
            low = tl.load(WEIGHT + base + lanes[:, None] % (GROUP_SIZE // 2), valid, other=0).to(tl.int32)
            code = (low >> (4 * (lanes[:, None] // (GROUP_SIZE // 2)))) & 15
            if BITS == 6:
                high = tl.load(WEIGHT + base + (GROUP_SIZE // 2) + lanes[:, None] % (GROUP_SIZE // 4),
                               valid, other=0).to(tl.int32)
                code = code | (((high >> (2 * (lanes[:, None] // (GROUP_SIZE // 4)))) & 3) << 4)
            b = (code - (1 << (BITS - 1))).to(tl.int8)
        dot = tl.dot(a, b, out_dtype=tl.int32)
        act_scale = tl.load(ACT_SCALES + rows * GROUPS + group, rows < M, other=0)
        weight_scale = tl.load(WEIGHT_SCALES + columns * GROUPS + group, columns < N, other=0)
        # Each K group has its own scale. Match addcmul(dot, a_scale * w_scale)
        # in the original group order, rather than scaling one full-K dot.
        scale = act_scale[:, None] * weight_scale[None, :]
        accumulator = tl.fma(dot.to(tl.float32), scale, accumulator)
    tl.store(OUTPUT + rows[:, None] * N + columns[None, :], accumulator,
             (rows[:, None] < M) & (columns[None, :] < N))


def quantize_rows(flat: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    m, k = flat.shape
    groups = k // group_size
    quantized = torch.empty((m, k), device=flat.device, dtype=torch.int8)
    scales = torch.empty((m, groups), device=flat.device, dtype=torch.float32)
    if m:
        block_k = max(32, triton.next_power_of_2(group_size))
        quantize_groups[(triton.cdiv(m, 16), groups)](
            flat, quantized, scales, m, k, groups, group_size, 16, block_k,
            num_warps=4, enable_fp_fusion=False,
        )
    return quantized, scales


def int8_quantize_groups(x: Tensor, group_size: int) -> tuple[Tensor, Tensor]:
    """Quantize flattened rows and return INT8 activations with FP32 group scales."""
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("INT8 linear requires CUDA FP16, BF16 or FP32 activations")
    if x.ndim < 1 or min(group_size, x.shape[-1]) < 1 or x.shape[-1] % group_size:
        raise ValueError("INT8 activation width must divide into whole groups")
    with torch.cuda.device(x.device):
        return quantize_rows(x.reshape(-1, x.shape[-1]).contiguous(), group_size)


def weight_layout(weight: Tensor, weight_scale: Tensor, width: int, device: torch.device) -> tuple[int, int]:
    if weight.ndim != 2 or weight_scale.ndim != 2:
        raise ValueError("INT8 weights and scales must be two-dimensional")
    n, k = weight.shape
    groups = weight_scale.shape[1]
    if min(n, k, groups) < 1 or weight_scale.shape[0] != n or k % groups or width != k:
        raise ValueError("INT8 weight/scale shapes must match the input and divide K into whole groups")
    for tensor, dtype in ((weight, torch.int8), (weight_scale, torch.float32)):
        if tensor.device != device or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError("INT8 weights/scales must have their declared dtype, be contiguous and share x's device")
    return n, groups


# (rows, out_features, in_features, group_size) -> output tile width.
# Only measured BF16 projections on SM 12.0 qualify. All offsets fit int32,
# rows are multiples of 8 and the output width is a whole number of tiles.
_SM120_TILES = {
    (16512, 12288, 4096, 64): 128,
    (16512, 4096, 10880, 64): 64,
    (16512, 21760, 4096, 128): 64,
    (16512, 4096, 4096, 64): 64,
    (3096, 12288, 4096, 64): 64,
    (3096, 21760, 4096, 128): 64,
    (3096, 4096, 4096, 64): 64,
}


@triton.jit
def _tiled_int8(
    X, XS, W, WS, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    GROUP_SIZE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    # Group eight row tiles to reuse weights. The last group can be shorter.
    pid = tl.program_id(0)
    span = 8 * (N // BN)
    first = (pid // span) * 8
    count = tl.minimum(tl.cdiv(M, BM) - first, 8)
    rows = (first + (pid % span) % count) * BM + tl.arange(0, BM)
    cols = ((pid % span) // count) * BN + tl.arange(0, BN)
    read_rows = tl.max_contiguous(tl.multiple_of(rows % M, 8), 8)
    lanes = tl.arange(0, GROUP_SIZE)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for group in range(K // GROUP_SIZE):
        k = group * GROUP_SIZE + lanes
        a = tl.load(X + read_rows[:, None] * K + k[None, :])
        b = tl.load(W + cols[None, :] * K + k[:, None])
        dot = tl.dot(a, b, out_dtype=tl.int32)
        # Transposed scales are contiguous across the tile for each group.
        sa = tl.load(XS + group * M + read_rows)
        sb = tl.load(WS + group * N + cols)
        acc = tl.fma(dot.to(tl.float32), sa[:, None] * sb[None, :], acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, rows[:, None] < M)


def int8_matmul(quantized, scales, weight, weight_scale, output, *, bits=8):
    m, k = quantized.shape
    n, groups = weight_scale.shape
    group_size = k // groups
    tile = _SM120_TILES.get((m, n, k, group_size)) if bits == 8 else None
    if (tile and output.dtype == torch.bfloat16 and quantized.is_cuda
            and active.get().mode != "compat"
            and torch.cuda.get_device_capability(quantized.device) == (12, 0)):
        _tiled_int8[(triton.cdiv(m, 128) * (n // tile),)](
            quantized, scales.t().contiguous(), weight, weight_scale.t().contiguous(),
            output, m, n, k, group_size, 128, tile,
            num_warps=tile // 16, num_stages=3, enable_fp_fusion=False,
        )
        return
    block_k = max(32, triton.next_power_of_2(group_size))
    block_m, block_n, warps = 16, 64, 4
    if min(m, n) >= 128 and block_k <= 128:
        block_m, block_n, warps = (128, 128, 8) if m * n >= (1 << 24) else (64, 128, 4)
    grouped_matmul[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        quantized, scales, weight, weight_scale, output, m, n, k, groups, group_size,
        block_m, block_n, block_k, bits, num_warps=warps, num_stages=2, enable_fp_fusion=False,
    )


def int8_linear_prequantized(
    quantized: Tensor, scales: Tensor, weight: Tensor, weight_scale: Tensor, *, dtype: torch.dtype,
) -> Tensor:
    """Project contiguous INT8 rows with their original FP32 group scales."""
    if (quantized.ndim != 2 or not quantized.is_cuda or quantized.dtype != torch.int8
            or not quantized.is_contiguous() or dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("INT8 projection requires contiguous CUDA INT8 rows and a floating-point output dtype")
    m, k = quantized.shape
    n, groups = weight_layout(weight, weight_scale, k, quantized.device)
    if (scales.shape != (m, groups) or scales.dtype != torch.float32 or scales.device != quantized.device
            or not scales.is_contiguous()):
        raise ValueError("INT8 activation scales must be contiguous FP32 [M,K/G] on the rows' device")
    output = torch.empty((m, n), device=quantized.device, dtype=dtype)
    if m:
        with torch.cuda.device(quantized.device):
            int8_matmul(quantized, scales, weight, weight_scale, output)
    return output


def int8_linear(x: Tensor, weight: Tensor, weight_scale: Tensor) -> Tensor:
    """Apply [N,K] INT8 weights with FP32 [N,K/G] scales; keep x's dtype and leading shape."""
    if not x.is_cuda or x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("INT8 linear requires CUDA FP16, BF16 or FP32 activations")
    if x.ndim < 1:
        raise ValueError("INT8 weights and scales must be two-dimensional")
    k = x.shape[-1]
    n, groups = weight_layout(weight, weight_scale, k, x.device)
    flat = x.reshape(-1, k).contiguous()
    m = flat.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m:
        with torch.cuda.device(x.device):
            quantized, scales = quantize_rows(flat, k // groups)
            int8_matmul(quantized, scales, weight, weight_scale, output)
    return output.reshape(*x.shape[:-1], n)
