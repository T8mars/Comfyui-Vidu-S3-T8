"""Cross-compile the bundled Sage kernels for Ada. This does not run them on a 4090."""
import os
from pathlib import Path
import sys

from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile

sys.path.insert(0, os.getenv("VIDU_CODE", str(Path(__file__).resolve().parents[1])))
from vidus3.engine.transformer.triton_ops.sage.attn_qk_int8_per_block import _attn_fwd
from vidus3.engine.transformer.triton_ops.sage.quant_per_block import quant_per_block_int8_kernel


def check(fn, types, constants, warps, aligned):
    signature = dict(zip(fn.arg_names, types))
    signature.update(dict.fromkeys(constants, "constexpr"))
    assert set(signature) == set(fn.arg_names)
    attrs = {}
    for idx, name in enumerate(fn.arg_names):
        if (signature[name].startswith("*") and name != "Lse") or (aligned and name.startswith("stride_")):
            attrs[(idx,)] = [["tt.divisibility", 16]]
    source = ASTSource(fn, signature=signature, constexprs=constants, attrs=attrs)
    kernel = compile(source, target=GPUTarget("cuda", 89, 32), options=dict(num_warps=warps, num_stages=3))
    print("sm89", fn.__name__, constants, "aligned", aligned, "shared bytes", kernel.metadata.shared)
    assert kernel.asm["cubin"] and kernel.metadata.shared <= 99 * 1024


if __name__ == "__main__":
    for block in (128, 64):
        check(quant_per_block_int8_kernel, ["*bf16", "*i8", "*fp32"] + ["i32"] * 9 + ["fp32"],
              dict(C=128, BLK=block), warps=4, aligned=False)
    for aligned in (False, True):
        check(_attn_fwd, ["*i8", "*i8", "*fp16", "*fp32", "*fp32", "*bf16", "constexpr", "*fp32"] + ["i32"] * 18,
              dict(mask=None, H=24, num_kv_groups=1, HEAD_DIM=128, BLOCK_M=128, BLOCK_N=64, STAGE=1,
                   RETURN_LSE=False), warps=8, aligned=aligned)
