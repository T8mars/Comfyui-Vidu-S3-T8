"""Optional mixed-precision Mini MLPs. The original T8/S3 export is read-only."""
from __future__ import annotations

import torch
from torch import nn

from .quantized import Int8Linear


def pack_rows(weight, scale, bits):
    """Reduce a W8 group and adjust its FP32 scale. Pack signed codes into 2/3 planes."""
    if bits not in (4, 6) or weight.dtype != torch.int8 or scale.dtype != torch.float32:
        raise ValueError("Expected W8 and FP32 scales for 4/6-bit packing")
    n, k = weight.shape
    groups = scale.shape[1]
    if not groups or k % groups or k // groups not in (64, 128) or scale.shape[0] != n:
        raise ValueError("Unsupported Mini MLP group layout")
    w = weight.reshape(n, groups, -1).float()
    midpoint = 1 << (bits - 1)
    peak = w.abs().amax(-1).clamp_min_(1)
    # Multiplication first keeps exact half-integers on a tie, even on CUDA.
    factor = peak / (midpoint - 1)
    codes = w.mul_(midpoint - 1).div_(peak.unsqueeze(-1)).round_().add_(midpoint).to(torch.uint8)
    a, b = codes.chunk(2, dim=-1)
    packed = (a & 15) | ((b & 15) << 4)
    if bits == 6:
        a, b, c, d = (codes >> 4).chunk(4, dim=-1)
        packed = torch.cat((packed, a | (b << 2) | (c << 4) | (d << 6)), dim=-1)
    return packed.reshape(n, -1), scale * factor


class CompactLinear(nn.Module):
    """Unpack in registers immediately before each INT8 tensor-core dot."""
    def __init__(self, original, bits, device, check):
        super().__init__()
        self.bits = bits
        n, self.width = original.weight.shape
        self.register_buffer("weight", torch.empty((n, self.width * bits // 8), dtype=torch.uint8, device="cpu"))
        self.register_buffer("weight_scale", torch.empty_like(original.weight_scale, device="cpu"))
        self.bias = original.bias
        # Bound temporary CUDA workspace, including for the 10880-channel down projection.
        for start in range(0, n, 2048):
            check()
            sl = slice(start, start + 2048)
            data, scales = pack_rows(original.weight[sl].to(device), original.weight_scale[sl].to(device), bits)
            self.weight[sl].copy_(data)
            self.weight_scale[sl].copy_(scales)

    def forward(self, x):
        from ..triton_ops.int8 import int8_matmul, int8_quantize_groups
        if x.shape[-1] != self.width or self.weight.device != x.device or self.weight_scale.device != x.device:
            raise ValueError("Mini low-bit projection has inconsistent width or placement")
        rows, scales = int8_quantize_groups(x, self.width // self.weight_scale.shape[1])
        output = torch.empty((rows.shape[0], self.weight.shape[0]), dtype=x.dtype, device=x.device)
        if len(rows):
            with torch.cuda.device(x.device):
                int8_matmul(rows, scales, self.weight, self.weight_scale, output, bits=self.bits)
        result = output.reshape(*x.shape[:-1], self.weight.shape[0])
        return result if self.bias is None else result + self.bias


def compact_mini(model, bits, policy):
    # Protect the input/output blocks, all attention projections and the refiner.
    # Keep the same activation scales, group boundaries and dot accumulation order.
    blocks = model.vidu_blocks
    before = after = count = 0
    for i in range(1, len(blocks) - 1):
        policy.progress("quantize", i - 1, len(blocks) - 2)
        for name in ("x_mlp", "a_mlp", "c_mlp"):
            mlp = getattr(blocks[i], name, None)
            if mlp is None:
                continue
            for key in ("linear_fc1", "linear_fc2"):
                old = getattr(mlp, key)
                if not isinstance(old, Int8Linear):
                    raise ValueError("Mixed precision requires the official INT8 Mini checkpoint")
                layer = CompactLinear(old, bits, model.device, policy.check)
                setattr(mlp, key, layer)
                before += old.weight.numel()
                after += layer.weight.numel()
                count += 1
    policy.progress("quantize", len(blocks) - 2, len(blocks) - 2)
    if policy.profile is not None:
        policy.profile["mixed_precision"] = {"mlp_bits": bits, "projections": count,
                                            "saved_weight_bytes": before - after, "activation_bits": 8}
