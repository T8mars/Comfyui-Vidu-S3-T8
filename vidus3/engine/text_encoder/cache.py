"""Bounded, process-local, CPU-only cache. No user text or model instances are stored."""
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from threading import RLock


def signature(root, device):
    root = Path(root).resolve()
    # Include tokenizer/config changes and atomic replacements, not just file names.
    state = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.name.endswith(".part"):
            continue
        stat = path.stat()
        state.append((path.name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns))
    if str(device) == "cuda":
        import torch
        device = f"cuda:{torch.cuda.current_device()}"
    return str(root), tuple(state), str(device), "bf16", 4096


class TensorCache:
    def __init__(self, limit=8, max_bytes=64 << 20):
        self.limit, self.max_bytes = limit, max_bytes
        self.lock = RLock()
        self.entries = OrderedDict()
        self.size = 0

    def get(self, key):
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return tuple(t.clone() for t in self.entries[key][0])

    def put(self, key, pair):
        amount = sum(t.numel() * t.element_size() for t in pair)
        if amount > self.max_bytes or not self.limit:
            return
        stored = tuple(t.detach().cpu().clone() for t in pair)
        with self.lock:
            if key in self.entries:
                self.size -= self.entries.pop(key)[1]
            while self.entries and (len(self.entries) >= self.limit or self.size + amount > self.max_bytes):
                self.size -= self.entries.popitem(last=False)[1][1]
            self.entries[key] = stored, amount
            self.size += amount

    def clear(self):
        with self.lock:
            self.entries.clear()
            self.size = 0


CaptionCache = TensorCache
offline = TensorCache()
audio_features = TensorCache(limit=2, max_bytes=32 << 20)


def file_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def tensor_digest(samples):
    import torch
    view = samples.detach().cpu().contiguous()
    raw = memoryview(view.view(torch.uint8).numpy()).cast("B")
    return tuple(view.shape), str(view.dtype), sha256(raw).digest()


def audio_key(samples, duration, *model_dirs):
    state = []
    for root in model_dirs:
        root = Path(root)
        files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        state.extend(file_identity(path) for path in files)
    return duration, tensor_digest(samples), tuple(state)


image_latents = TensorCache(limit=2, max_bytes=24 << 20)


def encode_prompts(root, device, prompts, factory, policy, *, multi=False, cache=offline):
    cache = None if multi or policy.mode == "compat" else cache
    context = signature(root, device) if cache is not None else None
    encoder = None
    results = []
    try:
        for i, prompt in enumerate(prompts):
            policy.check()
            policy.progress("text", i, len(prompts))
            key = context, sha256(prompt.encode("utf8")).digest()
            pair = cache.get(key) if cache is not None else None
            if pair is None:
                if encoder is None:
                    encoder = factory(str(root), device=device, dtype="bf16", pipeline_parallel=multi)
                hidden, mask = encoder.encode(prompt, return_attention_mask=True)
                pair = hidden.cpu().clone(), mask.cpu().clone()
                del hidden, mask
                policy.check()
                if cache is not None and signature(root, device) == context:
                    cache.put(key, pair)
            elif policy.profile is not None:
                policy.profile["text_cache_hits"] = policy.profile.get("text_cache_hits", 0) + 1
            results.append(pair)
        return results
    finally:
        if encoder is not None:
            encoder.release()
