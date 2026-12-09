"""Single-pass RMS modulation and normalized rotary embeddings for SM 12.0."""
import torch
import triton
import triton.language as tl

from ...placement import active


def enabled(x):
    return (active.get().attention == "sage_triton" and x.is_cuda and x.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(x.device) == (12, 0))


@triton.jit
def _affine(X, MOD, SEL, RES, OUT, XROW: tl.constexpr, MROW: tl.constexpr,
            RROW: tl.constexpr, ADD: tl.constexpr, SELECT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 4096)
    value = tl.load(X + row * XROW + col).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / 4096.0 + 1.e-6)
    if SELECT:
        slot = tl.load(SEL + row).to(tl.int32)
        scale = tl.load(MOD + slot * MROW + col)
    else:
        scale = tl.load(MOD + col)
    result = (value * inverse * scale).to(tl.bfloat16)
    if ADD:
        result = (tl.load(RES + row * RROW + col).to(tl.float32) + result.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + row * 4096 + col, result)


def affine(x, modulation, residual, selector):
    batch, n, hidden = x.shape
    if (batch != 1 or hidden != 4096 or n < 1000 or x.stride(-1) != 1
            or modulation.device != x.device or modulation.stride(-1) != 1
            or modulation.shape != ((hidden,) if selector is None else (2, hidden))
            or (selector is not None and (selector.device != x.device or selector.shape != (n,)
                                           or not selector.is_contiguous()))
            or (residual is not None and (residual.device != x.device or residual.shape != x.shape
                                           or residual.stride(-1) != 1))):
        return None
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _affine[(n,)](x, modulation, selector, residual, out, x.stride(1), modulation.stride(0),
                 residual.stride(1) if residual is not None else 0, residual is not None,
                 selector is not None, num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _rotary(X, W, COS, SIN, OUT, N: tl.constexpr, TOKEN: tl.constexpr, HEAD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * 8 + tl.arange(0, 8)
    token, head = row // 32, row % 32
    lane = tl.arange(0, 128)
    # The temporal, height and width subspaces have widths 32, 48 and 48.
    start = tl.where(lane < 32, 0, tl.where(lane < 80, 32, 80))
    half = tl.where(lane < 32, 16, 24)
    first = lane - start < half
    partner = tl.where(first, lane + half, lane - half)
    base = token * TOKEN + head * HEAD
    x = tl.load(X + base[:, None] + lane[None, :]).to(tl.float32)
    y = tl.load(X + base[:, None] + partner[None, :]).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(x * x, 1) / 128.0 + 1.e-6)
    u = x * inverse[:, None] * tl.load(W + lane)[None, :].to(tl.float32)
    v = y * inverse[:, None] * tl.load(W + partner)[None, :].to(tl.float32)
    phase = tl.where(first, lane - start, lane - start - half) + start // 2
    offset = token[:, None] * 64 + phase[None, :]
    result = u * tl.load(COS + offset) + tl.where(first[None, :], -v, v) * tl.load(SIN + offset)
    tl.store(OUT + (head * N + token)[:, None] * 128 + lane[None, :], result.to(tl.bfloat16))


def rotary(x, norm, phases):
    n = x.size(2)
    if (x.shape != (1, 32, n, 128) or n < 256 or x.stride(-1) != 1
            or tuple(phases.widths) != (32, 48, 48)
            or any(t.device != x.device or t.shape != (n, 64) or not t.is_contiguous()
                   for t in (phases.cos, phases.sin))
            or norm.weight.shape != (128,) or not norm.weight.is_contiguous()):
        return None
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    _rotary[(n * 4,)](x, norm.weight, phases.cos, phases.sin, out, n, x.stride(2), x.stride(1),
                       num_warps=4, enable_fp_fusion=False)
    return out
