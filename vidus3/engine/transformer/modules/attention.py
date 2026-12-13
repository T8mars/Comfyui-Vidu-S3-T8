"""Modified for the native Torch SDPA path on Windows and optional accelerated kernels."""

import torch
from torch import Tensor
from ...placement import active

try:
    from flash_attn import flash_attn_func as _flash
except (ImportError, OSError, RuntimeError):
    _flash = None
try:
    from sageattention import sageattn_qk_int8_pv_fp8_cuda, sageattn_qk_int8_pv_fp8_cuda_sm90
except (ImportError, OSError, RuntimeError):
    sageattn_qk_int8_pv_fp8_cuda = sageattn_qk_int8_pv_fp8_cuda_sm90 = None


def validate_official(device, task):
    # Editing needs Flash for its backbone. Both refiners use the Sage path,
    # except on SM100/103 where the original backend uses Flash.
    cap = torch.cuda.get_device_capability(device)
    if (task == "editing" or cap in ((10, 0), (10, 3))) and _flash is None:
        raise RuntimeError("官方注意力模式缺少 FlashAttention，请安装匹配的扩展或选择 auto / sdpa")
    if cap not in ((10, 0), (10, 3)) and (cap not in ((9, 0), (8, 9), (12, 0), (12, 1))
                                            or sageattn_qk_int8_pv_fp8_cuda is None):
        raise RuntimeError("当前 GPU 或安装环境不支持官方 SageAttention，请选择 auto / sdpa")


def _record(name):
    profile = active.get().profile
    if profile is not None:
        calls = profile.setdefault("attention_calls", {})
        calls[name] = calls.get(name, 0) + 1


def _supports_acceleration(mode, capability):
    if mode == "sage_triton":
        return capability in ((8, 9), (12, 0))
    return mode == "cudnn" and capability == (12, 0)


def _accelerated(q, k, v, mode, layout, causal=False):
    """Use per-call kernels without changing the ComfyUI host's SDPA preferences."""
    q, k, v = (t.transpose(1, 2) if layout == "NHD" else t for t in (q, k, v))
    def fallback():
        _record("sdpa")
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal)

    result = None
    if (not causal and q.is_cuda and q.ndim == k.ndim == v.ndim == 4
            and q.shape[:2] == k.shape[:2] and k.shape == v.shape and q.size(0) == 1
            and q.size(-1) == k.size(-1) == 128 and min(q.size(2), k.size(2)) >= 256
            and all(t.dtype == torch.bfloat16 and t.device == q.device and t.stride(-1) == 1
                    and sum((s - 1) * d for s, d in zip(t.shape, t.stride())) < 2**31
                    for t in (q, k, v))
            and _supports_acceleration(mode, capability := torch.cuda.get_device_capability(q.device))):
        with torch.cuda.device(q.device):
            if mode == "sage_triton":
                from ..triton_ops.sage.quant_per_block import per_block_int8
                from ..triton_ops.sage.attn_qk_int8_per_block import forward
                from triton.runtime.errors import OutOfResources
                try:
                    # Keep the shared-memory footprint below Ada's per-block limit.
                    qi, qs, ki, ks = per_block_int8(q, k, km=k.mean(dim=2, keepdim=True))
                    result = forward(qi, ki, v.to(torch.float16), qs, ks, output_dtype=q.dtype,
                                     num_stages=3 if capability == (8, 9) else 4)[0]
                except OutOfResources:
                    profile = active.get().profile
                    if profile is not None:
                        profile["sage_triton_fallback"] = "triton_out_of_resources"
                else:
                    _record("sage_triton")
            elif hasattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention"):
                # Older CUDA/cuDNN builds may have the operator but lack a
                # kernel for a particular stride pattern. Preserve their SDPA path.
                try:
                    result = torch.ops.aten._scaled_dot_product_cudnn_attention(
                        q, k, v, None, False)[0]
                except (NotImplementedError, RuntimeError) as error:
                    if isinstance(error, torch.OutOfMemoryError) or not any(
                        reason in str(error).lower() for reason in
                        ("not supported", "not_supported", "not compiled", "no execution plans",
                         "no execution plan", "not implemented", "requires cudnn")):
                        raise
                if result is not None:
                    _record("cudnn")
    if result is None:
        result = fallback()
    return result.transpose(1, 2) if layout == "NHD" else result


def flash_attn_func(q, k, v, causal=False):
    mode = active.get().attention
    if mode in ("cudnn", "sage_triton"):
        return _accelerated(q, k, v, mode, "NHD", causal)
    if _flash is not None and q.is_cuda and active.get().attention != "sdpa":
        _record("flash")
        return _flash(q, k, v, causal=causal)
    if active.get().attention == "official":
        raise RuntimeError("官方注意力模式需要匹配当前环境的 FlashAttention")
    _record("sdpa")
    result = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal,
    )
    return result.transpose(1, 2).contiguous()


def sage_attention(q: Tensor, k: Tensor, v: Tensor, *, tensor_layout: str = "NHD") -> Tensor:
    if tensor_layout not in ("NHD", "HND"):
        raise ValueError(f"Invalid attention tensor layout: {tensor_layout}")
    mode = active.get().attention
    if mode in ("cudnn", "sage_triton"):
        return _accelerated(q, k, v, mode, tensor_layout)
    if active.get().attention == "sdpa" or not q.is_cuda or sageattn_qk_int8_pv_fp8_cuda is None:
        if active.get().attention == "official" and (not q.is_cuda or torch.cuda.get_device_capability(q.device) not in ((10, 0), (10, 3))):
            raise RuntimeError("官方注意力模式需要匹配当前环境的 SageAttention")
        if tensor_layout == "NHD":
            return flash_attn_func(q, k, v)
        return flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    capability = torch.cuda.get_device_capability(q.device)
    with torch.cuda.device(q.device):
        if capability == (9, 0):
            _record("sage_sm90")
            return sageattn_qk_int8_pv_fp8_cuda_sm90(
                q, k, v, tensor_layout=tensor_layout, is_causal=False,
                qk_quant_gran="per_thread", pv_accum_dtype="fp32+fp32", smooth_k=True,
            )
        if capability in ((8, 9), (12, 0), (12, 1)):
            _record("sage")
            # Sage's supported Blackwell quantizer uses per-warp Q/K blocks.
            granularity = "per_thread" if capability == (8, 9) else "per_warp"
            return sageattn_qk_int8_pv_fp8_cuda(
                q, k, v, tensor_layout=tensor_layout, is_causal=False,
                qk_quant_gran=granularity, pv_accum_dtype="fp32+fp32", smooth_k=True, smooth_v=False,
            )
        if capability in ((10, 0), (10, 3)):
            if tensor_layout == "NHD":
                return flash_attn_func(q, k, v, causal=False)
            if tensor_layout == "HND":
                result = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=False)
                return result.transpose(1, 2)
            raise ValueError(f"Invalid attention tensor layout: {tensor_layout}")
    if active.get().attention == "auto":
        if tensor_layout == "NHD":
            return flash_attn_func(q, k, v)
        return flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    raise NotImplementedError(f"Avatar and Refiner attention is unavailable for SM{capability[0]}{capability[1]}")
