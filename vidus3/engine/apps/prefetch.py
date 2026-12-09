"""Overlap CPU-only preparation of the offline refiner with backbone inference."""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import replace
import os
import threading

import torch
from torch import nn
from ..placement import active, branch_tensors, place, running


def available_ram():
    if os.name != "nt":
        return 0
    import ctypes
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    *[(name, ctypes.c_uint64) for name in ("total", "available", "page", "free_page",
                                                           "virtual", "free_virtual", "extended")]]
    m = Memory()
    m.length = ctypes.sizeof(m)
    return m.available if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else 0


def identity(stream):
    s = os.fstat(stream.fileno())
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


class RefinerPrefetch:
    def __init__(self, args, device, build):
        self.args, self.device, self.build = args, device, build
        self.pool = self.future = None
        self.stop = threading.Event()

    def __enter__(self):
        return self

    def start(self):
        policy = active.get()
        if (policy.attention != "sage_triton" or policy.mode != "auto" or policy.precision != "quantized"
                or self.args.multi or policy.live or self.device.type != "cuda"
                or torch.cuda.get_device_capability(self.device) != (12, 0)
                or available_ram() < (14 << 30)):
            return
        self.pool = ThreadPoolExecutor(max_workers=1)
        # No progress, cancellation or UI callbacks on the loader thread.
        self.future = self.pool.submit(self._prepare, replace(policy, check=self._check, profile=None))

    def _check(self):
        if self.stop.is_set():
            raise InterruptedError("Refiner prefetch stopped")

    def _prepare(self, policy):
        with torch.inference_mode(), running(policy):
            model = self.build(self.args, self.device, defer_placement=True)
            # Materialize up to four GiB of read-only mapped weights in pageable
            # CPU RAM. The hot path transfers these during ordinary placement.
            seen = {}
            copied = 0
            for block in model.vidu_blocks:
                for _, table, name, tensor in branch_tensors(block):
                    self._check()
                    source = getattr(tensor, "_vidu_source", None)
                    if source is None or not tensor.is_contiguous() or copied + tensor.nbytes > 4 << 30:
                        continue
                    if available_ram() < (10 << 30) + tensor.nbytes:
                        return model, seen, copied
                    filename, offset, expected = source
                    with open(filename, "rb", buffering=0) as stream:
                        if identity(stream) != expected:
                            raise RuntimeError("精修模型分片已变更，请重新加载")
                        try:
                            data = torch.empty_like(tensor, device="cpu")
                        except (MemoryError, torch.OutOfMemoryError):
                            return model, seen, copied
                        stream.seek(offset)
                        target = memoryview(data.view(torch.uint8).numpy()).cast("B")
                        for i in range(0, len(target), 8 << 20):
                            self._check()
                            part = target[i:i + (8 << 20)]
                            if stream.readinto(part) != len(part):
                                raise EOFError("精修模型分片读取不完整")
                        if identity(stream) != expected:
                            raise RuntimeError("精修模型分片已变更，请重新加载")
                    seen[filename] = expected
                    table[name] = nn.Parameter(data, requires_grad=False) if isinstance(tensor, nn.Parameter) else data
                    copied += tensor.nbytes
            return model, seen, copied

    def take(self):
        if self.future is None:
            return self.build(self.args, self.device)
        while not self.future.done():
            active.get().check()
            try:
                self.future.result(timeout=0.1)
            except FutureTimeout:
                continue
        model, seen, copied = self.future.result()
        self.future = None
        for filename, expected in seen.items():
            with open(filename, "rb") as stream:
                if identity(stream) != expected:
                    raise RuntimeError("精修模型分片已变更，请重新加载")
        place(model)
        if active.get().profile is not None:
            active.get().profile["refiner_prefetch_bytes"] = copied
        return model

    def __exit__(self, *_):
        self.stop.set()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        self.future = None
