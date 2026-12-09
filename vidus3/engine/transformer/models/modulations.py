"""Bounded CPU cache of time-step modulations derived from immutable weights."""
from pathlib import Path
import torch
from ...placement import active
from ...text_encoder.cache import TensorCache


_cache = TensorCache(limit=4, max_bytes=48 << 20)


def key(model, times):
    policy = active.get()
    if (policy.live or policy.attention not in ("cudnn", "sage_triton")
            or getattr(model, "cp_group", None) is not None):
        return None
    checkpoint = Path(model.path)
    root = checkpoint.parent
    names = sorted([*root.glob("*.safetensors"), *root.glob("*.json")])
    files = []
    for path in names:
        info = path.stat()
        files.append((path.name, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns))
    return (str(checkpoint.absolute()), tuple(files), type(model).__name__, model.task,
            tuple(times), str(model.dtype), torch.get_num_threads())


def prepare(model, times, source_key):
    # Manifest, configuration and weight identities are checked around loading.
    usable = source_key is not None and source_key == key(model, times)
    saved = _cache.get(source_key) if usable else None
    blocks = model.vidu_blocks
    if saved is not None:
        buffers = iter(saved)
        for block in blocks:
            for branch in ("x", "a", "c"):
                name = branch + "_adamod"
                if getattr(block, name, None) is not None:
                    block.register_buffer(branch + "_modulation", next(buffers), persistent=False)
                    setattr(block, name, None)
        model.final_layer.register_buffer("scale", next(buffers), persistent=False)
        model.final_layer.adaln_modulation = None
        if active.get().profile is not None:
            active.get().profile.setdefault("modulation_cache_hits", []).append(type(model).__name__)
    else:
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(model.timestep_embed(torch.tensor([t], dtype=model.dtype, device="cpu")) for t in times)
            for block in blocks:
                active.get().check()
                block.precompute_adaln(embeddings)
            model.final_layer.precompute_adaln(embeddings)
        if usable and source_key == key(model, times):
            result = [getattr(block, name) for block in blocks
                      for name in ("x_modulation", "a_modulation", "c_modulation") if hasattr(block, name)]
            _cache.put(source_key, (*result, model.final_layer.scale))
    model.timestep_embed = None
