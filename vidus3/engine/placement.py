"""Single-device placement and cancellation. Never patch global torch/Comfy state."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable
import os
import time
import torch
from torch import nn


@dataclass(frozen=True)
class Policy:
    mode: str = "auto"
    check: Callable = lambda: None
    progress: Callable = lambda *_: None
    attention: str = "auto"
    live: bool = False
    precision: str = "quantized"
    # Per-job high water estimate for video KV and optional conditions.
    window_tokens: int = 0
    profile: dict | None = None


active = ContextVar("vidus3_policy", default=Policy())


@contextmanager
def running(policy):
    token = active.set(policy)
    try:
        yield
    finally:
        active.reset(token)


def footprint(module):
    return sum(t.numel() * t.element_size() for t in (*module.parameters(), *module.buffers()))


class ShardReader:
    """Bound the CPU working set when a Pro backbone is larger than physical RAM."""
    def __init__(self):
        self.buffers = [torch.empty(32 << 20, dtype=torch.uint8, device="cpu", pin_memory=True)
                        for _ in range(2)]
        self.events = [None, None]
        self.index = 0

    def copy(self, tensor, device):
        source = getattr(tensor, "_vidu_source", None)
        if source is None or not tensor.is_contiguous():
            return tensor.detach().to(device)
        filename, offset, identity = source
        profile = active.get().profile
        io_stats = None
        if profile is not None and profile.get("debug"):
            io_stats = profile.setdefault("shard_io", {"bytes": 0, "tensors": 0, "read_seconds": 0.,
                                                        "buffer_wait_seconds": 0.})
            io_stats["tensors"] += 1
        data = torch.empty(tensor.shape, dtype=tensor.dtype, device=device)
        dest = data.view(torch.uint8).reshape(-1)
        with open(filename, "rb", buffering=0) as f:
            info = os.fstat(f.fileno())
            if (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) != identity:
                raise RuntimeError("模型文件在生成过程中发生了变化，请重新加载")
            f.seek(offset)
            for chunk in dest.split(self.buffers[0].numel()):
                active.get().check()
                i = self.index
                self.index = 1 - i
                if self.events[i] is not None:
                    if io_stats is not None:
                        tick = time.perf_counter()
                    self.events[i].synchronize()
                    if io_stats is not None:
                        io_stats["buffer_wait_seconds"] += time.perf_counter() - tick
                buf = self.buffers[i][:chunk.numel()]
                if io_stats is not None:
                    tick = time.perf_counter()
                if f.readinto(memoryview(buf.numpy())) != chunk.numel():
                    raise EOFError("模型分片读取不完整，请检查磁盘和文件校验值")
                if io_stats is not None:
                    io_stats["read_seconds"] += time.perf_counter() - tick
                    io_stats["bytes"] += chunk.numel()
                chunk.copy_(buf, non_blocking=True)
                self.events[i] = torch.cuda.current_stream(device).record_event()
        return data


@contextmanager
def stage_module(block, device, reader=None, branches=None):
    """Retain the original mmap-backed CPU tensors, including nonpersistent buffers."""
    held = []
    profile = active.get().profile
    traffic = profile.setdefault("staged_bytes", {}) if profile is not None else None
    try:
        for path, module in block.named_modules():
            for is_param, table in ((True, module._parameters), (False, module._buffers)):
                for key, tensor in table.items():
                    if tensor is None or tensor.device == device:
                        continue
                    if branches is not None and branch(path, key) not in branches:
                        continue
                    if traffic is not None:
                        role = branch(path, key)
                        traffic[role] = traffic.get(role, 0) + tensor.numel() * tensor.element_size()
                    held.append((table, key, tensor))
                    data = reader.copy(tensor, device) if reader is not None else tensor.detach().to(device)
                    table[key] = nn.Parameter(data, requires_grad=False) if is_param else data
        yield block
    finally:
        for table, key, tensor in reversed(held):
            table[key] = tensor


def branch(path, key):
    """All shared state, including identity embeddings and Q/K norms, follows video."""
    name = key if path in ("", "self_attention") else path.removeprefix("self_attention.").split(".", 1)[0]
    if name.startswith("a_"):
        return "a"
    if name.startswith("c_"):
        return "c"
    return "x"


def branch_tensors(block):
    for path, mod in block.named_modules():
        for table in (mod._parameters, mod._buffers):
            for key, t in table.items():
                if t is not None:
                    yield branch(path, key), table, key, t


def iter_blocks(blocks, branches):
    # Never store a mutable phase on the model. Nested callers and cancellation
    # must not leave the next chunk in the preceding phase.
    if isinstance(blocks, StreamingBlocks) and active.get().mode != "compat":
        return blocks.iterate(branches)
    return iter(blocks)


class StreamingBlocks(nn.ModuleList):
    def __init__(self, blocks, device, resident, reader=None):
        super().__init__(blocks)
        self.device = device
        self.resident = resident
        self.reader = reader

    def __iter__(self):
        return self.iterate(None)

    def iterate(self, branches):
        for i, block in enumerate(super().__iter__()):
            active.get().check()
            if i < self.resident:
                yield block
            else:
                with stage_module(block, self.device, self.reader, branches):
                    yield block


def load_resident(items, device, check, *, parallel=False):
    """Copy immutable checkpoint tensors into their final parameter slots."""
    def assign(table, key, tensor, data):
        table[key] = nn.Parameter(data, requires_grad=False) if isinstance(tensor, nn.Parameter) else data

    bulk = []
    for table, key, t in items:
        check()
        source = getattr(t, "_vidu_source", None)
        if parallel and source is not None and t.is_contiguous() and (1 << 20) <= t.nbytes <= (128 << 20):
            bulk.append((table, key, t))
        else:
            assign(table, key, t, t.detach().to(device))
    if not bulk:
        return
    from concurrent.futures import ThreadPoolExecutor
    # Every worker owns one slot. Its previous DMA must finish before another
    # read writes to that slot. No file handles survive placement.
    width = max(t.nbytes for _, _, t in bulk)
    slots = min(4, len(bulk), (256 << 20) // width)
    try:
        buffers = torch.empty((slots, width), dtype=torch.uint8, device="cpu", pin_memory=True)
    except (torch.OutOfMemoryError, MemoryError):
        load_resident(bulk, device, check)
        return

    def fill(i, previous):
        if previous is not None:
            previous.synchronize()
        t = bulk[i][2]
        filename, offset, identity = t._vidu_source
        with open(filename, "rb", buffering=0) as stream:
            st = os.fstat(stream.fileno())
            if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != identity:
                raise RuntimeError("模型分片已变更，请重新加载")
            stream.seek(offset)
            if stream.readinto(memoryview(buffers[i % slots, :t.nbytes].numpy())) != t.nbytes:
                raise EOFError("模型分片读取不完整")
    stream = torch.cuda.current_stream(device)
    with ThreadPoolExecutor(slots) as pool:
        pending = [pool.submit(fill, i, None) for i in range(slots)]
        try:
            for i, (table, key, t) in enumerate(bulk):
                check()
                slot = i % slots
                pending[slot].result()
                src = buffers[slot, :t.nbytes].view(t.dtype).view(t.shape)
                assign(table, key, t, src.to(device, non_blocking=True))
                if i + slots < len(bulk):
                    pending[slot] = pool.submit(fill, i + slots, stream.record_event())
        finally:
            stream.synchronize()


def prioritize_video(blocks, device, budget, check, *, audio_first=False, parallel=False):
    resident = video = 0
    initial = budget
    selected = []
    for group in (("x", "a", "c") if audio_first else ("x", "ac")):
        count = 0
        for block in blocks:
            check()
            items = [(table, key, t) for role, table, key, t in branch_tensors(block)
                     if role in group and t.device != device]
            cost = sum(t.nbytes for _, _, t in items)
            if cost > budget:
                break
            selected.extend(items)
            budget -= cost
            count += 1
        if group == "x":
            video = count
        if group in ("ac", "c"):
            resident = count
        if count != len(blocks):
            break
    load_resident(selected, device, check, parallel=parallel)
    return resident, video, initial - budget


def place(model):
    """Run blocks in original order, keep a safe resident prefix and stream the remainder."""
    policy = active.get()
    model.eval().requires_grad_(False)
    if model.device.type == "cuda" and model.device.index is None:
        model.device = torch.device("cuda", torch.cuda.current_device())
    # Triton on Windows may reject CUDA-graph pointers allocated by the
    # ComfyUI async pool. Never change the host allocator to work around it.
    # SageAttention's CUDA extension is also unsafe under non-default stream /
    # CUDA-graph capture (produces NaNs on fully resident Linux SM 12.0 GPUs).
    uses_cuda_sage = (
        policy.attention in ("auto", "official")
        and model.device.type == "cuda"
        and torch.cuda.get_device_capability(model.device) in ((8, 9), (9, 0), (12, 0), (12, 1))
    )
    model.capture_graphs = (model.device.type == "cuda" and os.name != "nt"
                            and torch.cuda.get_allocator_backend() == "native"
                            and not uses_cuda_sage)
    backbone = hasattr(model, "window_chunks") or hasattr(model, "cache_frames")
    if policy.mode == "resident" or model.device.type != "cuda" or getattr(model, "tp_group", None) is not None or getattr(model, "cp_group", None) is not None:
        model.to(device=model.device)
        if policy.profile is not None:
            layers = len(model.vidu_blocks)
            policy.profile.setdefault("placement", []).append({
                "component": "backbone" if backbone else "refiner",
                "layers": layers, "video_resident": layers, "fully_resident": layers,
                "block_bytes": footprint(model.vidu_blocks),
            })
        return
    blocks = model.vidu_blocks
    for name, module in model.named_children():
        if name != "vidu_blocks":
            module.to(device=model.device)
    sizes = [footprint(block) for block in blocks]
    free, total = torch.cuda.mem_get_info(model.device)
    # Reserve activation, KV cache and one streamed block, separate from the weights.
    reserve = max(int(total * 0.20), 3 * 2**30)
    if policy.live:
        # Two stages, the VAE, and both sets of KV buffers coexist in live mode.
        reserve = max(reserve, (14 if getattr(model, "task", None) == "avatar" else 10) * 2**30)
    if backbone and getattr(model, "task", None) == "avatar":
        # The 19-frame speech/video window fills after the first six chunks.
        # Leaving only the short-clip budget causes WDDM to page every denoise step.
        gib = 12 if getattr(model, "gemm_backend", None) == "w4a8" else 10
        reserve = max(reserve, (gib + (4 if policy.live else 0)) * 2**30)
    elif backbone and getattr(model, "gemm_backend", None) == "w4a8":
        reserve = max(reserve, 8 * 2**30)
    mini = backbone and getattr(model, "gemm_backend", None) == "int8"
    avatar = getattr(model, "task", None) == "avatar"
    optimized = policy.mode != "compat"
    # Offline Avatar reads audio every window. Its caption cache normally
    # needs the caption branch only once. Keep the conservative budget for
    # streamed, live, longer context, smaller devices and untested GPUs.
    desktop_mini = (os.name == "nt" and policy.attention in ("sage_triton", "cudnn")
                    and policy.mode == "auto" and not policy.live
                    and getattr(model, "gemm_backend", None) == "int8"
                    and policy.precision == "quantized")
    tuned_avatar = (desktop_mini and mini and avatar and total >= 23 * 2**30
                    and 0 < policy.window_tokens <= 20500
                    and torch.cuda.get_device_capability(model.device) == (12, 0))
    if optimized and backbone and avatar:
        # A 19-frame 512 window costs ~7.2 GiB just in K/V. Account
        # separately for the new K/V, concatenation, references and WDDM.
        estimated_kv = policy.window_tokens * len(blocks) * 4096 * 2 * 2
        overhead = (4.5 if tuned_avatar else 7.5 if mini else 8) + (4 if policy.live else 0)
        reserve = max(reserve, estimated_kv + int(overhead * 2**30))
    if optimized and not backbone and avatar and not policy.live:
        reserve = max(reserve, 8 * 2**30)
    reserve = int(reserve)
    budget = max(0, free - reserve - max(sizes, default=0))
    resident = 0
    if mini and optimized:
        if policy.mode == "stream":
            budget = 0
        resident, video, used = prioritize_video(
            blocks, model.device, budget, policy.check, audio_first=tuned_avatar, parallel=desktop_mini)
    elif policy.mode != "stream":
        for size in sizes:
            if size > budget:
                break
            budget -= size
            resident += 1
    if not (mini and optimized):
        if desktop_mini:
            items = [(table, key, t) for i in range(resident)
                     for _, table, key, t in branch_tensors(blocks[i]) if t.device != model.device]
            load_resident(items, model.device, policy.check, parallel=True)
        else:
            for i in range(resident):
                policy.check()
                blocks[i].to(device=model.device)
        video, used = resident, sum(sizes[:resident])
    if policy.profile is not None:
        policy.profile.setdefault("placement", []).append({
            "component": "backbone" if backbone else "refiner", "layers": len(blocks),
            "video_resident": video, "fully_resident": resident, "block_bytes": used,
            "reserved_for_work_bytes": reserve, "free_before_blocks": free,
        })
    if resident < len(blocks):
        model.capture_graphs = False
        reader = ShardReader() if os.name == "nt" and getattr(model, "gemm_backend", None) == "w4a8" else None
        model.vidu_blocks = StreamingBlocks(blocks, model.device, resident, reader)
    policy.progress("placement", resident, len(blocks))
