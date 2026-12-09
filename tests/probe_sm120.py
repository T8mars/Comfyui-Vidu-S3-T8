"""Compare every tuned W8A8 tile with the compatibility kernel on SM 12.0."""
from pathlib import Path
import os
import sys

import torch

sys.path.insert(0, os.getenv("VIDU_CODE", str(Path(__file__).resolve().parents[1])))
from vidus3.engine.placement import Policy, running
from vidus3.engine.transformer.triton_ops import int8


@torch.inference_mode()
def check():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        print("Skipped: requires CUDA SM 12.0")
        return
    torch.manual_seed(45)
    for m, n, k, group in int8._SM120_TILES:
        q = torch.randint(-127, 128, (m, k), device="cuda", dtype=torch.int8)
        w = torch.randint(-127, 128, (n, k), device="cuda", dtype=torch.int8)
        sa = torch.rand(m, k // group, device="cuda") * 0.01
        sw = torch.rand(n, k // group, device="cuda") * 0.0008
        expected = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        actual = torch.empty_like(expected)
        with running(Policy(mode="compat")):
            int8.int8_matmul(q, sa, w, sw, expected)
        with running(Policy(mode="auto")):
            int8.int8_matmul(q, sa, w, sw, actual)
        assert torch.equal(expected.view(torch.int16), actual.view(torch.int16)), (m, n, k)
        print("PASS", m, n, k, group, flush=True)
        del q, w, sa, sw, expected, actual


if __name__ == "__main__":
    check()
