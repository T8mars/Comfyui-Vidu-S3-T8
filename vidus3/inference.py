"""Local S3 execution shared by the desktop product and the native ComfyUI extension."""
from __future__ import annotations
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict, replace
import gc
import hashlib
import json
import os
import tempfile
import threading
import time

from . import UPSTREAM_REVISION, __version__
from .request import Request
from .weights import file_size, encoder_index, export_precision

GPU_LOCK = threading.Lock()


def hash_file(path, check):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(4 << 20):
            check()
            h.update(chunk)
    return h.hexdigest()


def validate_model(job):
    from .engine.apps.checkpoint_manifest import read_export_manifest
    root = Path(job.root)
    backbone = root / job.model / "backbone" / export_precision(job.model, job.precision)
    refiner = root / "refiner" / job.task / "quantized"
    text = root / "local/text_encoder"
    wav = root / "local/wav2vec"
    vae = root / "local/video_vae/Wan2.2_VAE.pth"
    required = [vae, root / "lightvae/decoder.safetensors", text / "config.json"]
    if not (text / "tokenizer.json").is_file():
        required.append(text / "tokenizer.model")
    dirs = [backbone, refiner, text]
    if job.task == "avatar":
        required.extend([wav / "config.json", wav / "preprocessor_config.json", root / "audio_vae/config.json",
                         root / "audio_vae/model.safetensors"])
        dirs.append(wav)
    for folder in dirs:
        required.append(folder / "config.json")
        index = folder / "model.safetensors.index.json"
        if index.is_file():
            relative=index.relative_to(root).as_posix()
            try:
                mapping=encoder_index(index)[0] if folder == text else json.loads(index.read_text(encoding="utf8"))["weight_map"]
                if not isinstance(mapping,dict) or not mapping:
                    raise ValueError("empty weight map")
                if any(not isinstance(n,str) or Path(n).name!=n or not n.endswith(".safetensors") for n in mapping.values()):
                    raise ValueError("invalid shard name")
                names=set(mapping.values())
            except (ValueError,KeyError,TypeError) as error:
                raise ValueError(f"权重分片索引无效，请校验并修复模型：{relative}") from error
            required.extend(folder / n for n in names)
        else:
            required.append(folder / "model.safetensors")
    required.extend([d / "export_manifest.json" for d in (backbone, refiner)])
    missing = [p.relative_to(root).as_posix() for p in dict.fromkeys(required) if not file_size(p)]
    if missing:
        raise FileNotFoundError(f"{job.model} 缺少 {len(missing)} 个组件，请先检查模型目录或下载修复。 " + "、".join(missing[:5]))
    for folder, kind in ((backbone, job.variant), (refiner, "refiner")):
        read_export_manifest(folder, job.task, kind)
    return dict(model_root=root, backbone=backbone, refiner=refiner, video_vae=vae, text_encoder=text, wav2vec=wav)


def parameters(job, timeline, components, torch, device):
    text_device = job.text_device
    if job.multi:
        text_device = "cuda"
    elif text_device == "auto":
        text_device = "cuda" if torch.cuda.mem_get_info(device)[0] > 23 * 2**30 else "cpu"
    return SimpleNamespace(**components, task=job.task, variant=job.variant, multi=job.multi,
        audio=job.audio, video=job.video, image=job.image, reference_images=job.references,
        duration=job.duration, prompt=job.prompt, prompt_file=None, output=job.output,
        segments=[asdict(s) for s in timeline], frames=None, seed=job.seed,
        resolution=job.resolution, text_device=text_device,
        backbone_gemm_backend="bf16" if job.precision == "bf16" else ("w4a8" if job.variant == "pro" else "int8"),
        refiner_gemm_backend="int8")


def _execute(job, timeline, components, check, progress, preview, rank=0, *, retry_seconds=None):
    import torch
    import torch.distributed as dist
    from .engine.apps import validate_transformers as stages
    from .engine.placement import Policy, running
    from .media import OutputStream
    from contextlib import ExitStack
    from .engine.apps.prefetch import RefinerPrefetch
    device = torch.device("cuda", rank if job.multi else job.gpu)
    started = time.monotonic()
    report = dict(rank=rank, stages=[], tensors=[], prompt_changes=[], debug=job.debug, torch=torch.__version__,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device))
    policy = Policy(job.placement, check, progress, job.attention, precision=job.precision, profile=report)
    with torch.cuda.device(device), torch.inference_mode(), running(policy), ExitStack() as resources:
        if job.attention == "official":
            from .engine.transformer.modules.attention import validate_official
            validate_official(device, job.task)
        args = parameters(job, timeline, components, torch, device)
        report["text_device"] = args.text_device
        if job.attention == "sage_triton" and not job.multi:
            args.refiner_prefetch = resources.enter_context(RefinerPrefetch(args, device, stages.build_refiner))
        with stages.stage(report, "prepare_inputs"):
            data = stages.prepare_inputs(args, job.events) if rank == 0 else None
            if job.multi:
                payload = [data]
                dist.broadcast_object_list(payload, src=0, device=device)
                data = payload[0]
        with stages.stage(report, "encode_pixels"):
            stages.encode_pixels(args, data, device, report)
        tokens = 0
        if job.task == "avatar":
            grid = (data["height"] // 16) * (data["width"] // 16)
            frames = min(19, 1 + 3 * round(job.duration * 2))
            references = data.get("reference_latents", {})
            ref_tokens = max((sum(references[p].shape[-1] * references[p].shape[-2] for p in e.images)
                              for e in data["avatar_reference_timeline"]), default=0)
            tokens = frames * grid + ref_tokens + max(0, max(c["tokens"] for c in data["captions"]) - 512)
        with running(replace(policy, window_tokens=tokens)), stages.stage(report, "backbone"):
            low = stages.generate_low_res(args, data, device, report)
        job.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=job.output.parent, prefix=".s3-") as tmp:
            folder = Path(tmp)
            stream = OutputStream(job, data, folder, check, preview) if rank == 0 else None
            with stream if stream else nullcontext():
                args.sink = stream
                with stages.stage(report, "refiner_decode_feedback"):
                    stages.refine_decode(args, data, low, device, report)
            if job.multi:
                reports = [None] * dist.get_world_size()
                dist.all_gather_object(reports, report)
            else:
                reports = [report]
            if rank != 0:
                return
            progress("save", 0, 1)
            result = stream.mux()
            probe = stages.probe_output(result,check=check)
            video = next(s for s in probe["streams"] if s["codec_type"] == "video")
            if (int(video.get("nb_read_frames", 0)) != stream.expected or video["avg_frame_rate"] != "24/1"
                    or (video["width"], video["height"]) != (stream.width, stream.height)):
                raise ValueError("输出帧数、画幅或帧率与目标不一致")
            if job.task == "avatar" and not any(s["codec_type"] == "audio" for s in probe["streams"]):
                raise ValueError("数字人结果缺少音频")
            paths = [job.image, job.audio, job.video, *job.references, *(p for e in job.events for p in e.images)]
            for detail in reports:
                for change in detail.get("reference_changes", []):
                    change["images"] = len(change["images"])
            summary = dict(status="passed", version=__version__, upstream=UPSTREAM_REVISION,
                model=job.model, precision=job.precision, attention=job.attention, placement=job.placement,
                resolution=job.resolution, seed=job.seed, duration=job.duration,
                inputs_sha256=[hash_file(p, check) for p in paths if p],
                checkpoint_manifests={k:hash_file(components[k] / "export_manifest.json", check)
                                      for k in ("backbone", "refiner")},
                prompt_timeline=[{k:s[k] for k in ("start", "end", "tokens", "sha256")} for s in data["captions"]],
                ranks=reports, media=probe, seconds=time.monotonic()-started)
            if retry_seconds is not None:
                summary.update(requested_placement="auto", retry_reason="cuda_oom", retry_seconds=retry_seconds)
                summary["seconds"] += retry_seconds
            sidecar = folder / "result.json"
            sidecar.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
            progress("save", 1, 1)
            check()
            publish_pair(result, sidecar, job.output, check=check)
            return summary


def publish_pair(video, report, destination, *, check=lambda: None):
    """No overwrite, including simultaneous jobs targeting the same output."""
    sidecar = destination.with_suffix(".json")
    created = []
    try:
        for src, dst in ((report, sidecar), (video, destination)):
            check()
            try:
                os.link(src, dst)
                created.append(dst)
            except FileExistsError:
                raise
            except OSError:
                with src.open("rb") as f, dst.open("xb") as out:
                    created.append(dst)
                    while chunk := f.read(4 << 20):
                        check()
                        out.write(chunk)
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise


def _rank_worker(rank, job, timeline, components, rendezvous, messages):
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=4,
                            device_id=torch.device("cuda", rank))
    try:
        def update(*args):
            if rank == 0:
                messages.put(args)
        _execute(job, timeline, components, lambda: None, update, None, rank)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def distributed(job, timeline, components, check, progress):
    import torch.multiprocessing as mp
    import queue
    messages = mp.get_context("spawn").Queue()
    with tempfile.TemporaryDirectory(prefix="vidus3-nccl-") as tmp:
        init = (Path(tmp) / "group").as_uri()
        group = mp.spawn(_rank_worker, args=(job, timeline, components, init, messages), nprocs=4, join=False)
        try:
            while not group.join(timeout=.2):
                check()
                while True:
                    try:
                        progress(*messages.get_nowait())
                    except queue.Empty:
                        break
        finally:
            for proc in group.processes:
                if proc.is_alive():
                    proc.terminate()
                proc.join(timeout=5)
                if proc.is_alive():
                    proc.kill()
                    proc.join()
            messages.close()
    return json.loads(job.output.with_suffix(".json").read_text(encoding="utf8"))


def run(job: Request, *, check=lambda: None, progress=lambda *_: None, preview=None):
    """Execute in-process by default. No CLI, service, or remote video generation."""
    check()
    progress("preflight", 0, 1)
    job, timeline = job.validate()
    components = validate_model(job)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用的 NVIDIA CUDA GPU，请检查驱动和 PyTorch")
    if job.multi and (not torch.distributed.is_nccl_available() or torch.cuda.device_count() < 4):
        raise RuntimeError("四卡模式需要 NCCL 和 4 张可见的 CUDA 显卡")
    if not 0 <= job.gpu < torch.cuda.device_count():
        raise ValueError("所选 GPU 不存在")
    while not GPU_LOCK.acquire(timeout=.2):
        check()
    try:
        check()
        progress("preflight", 1, 1)
        if job.multi:
            return distributed(job, timeline, components, check, progress)
        started = time.monotonic()
        try:
            return _execute(job, timeline, components, check, progress, preview)
        except torch.cuda.OutOfMemoryError:
            if job.placement != "auto":
                raise
        # Leave the exception scope first so the traceback cannot retain the model.
        check()
        progress("retry_stream", 0, 1)
        gc.collect()
        with torch.cuda.device(job.gpu):
            torch.cuda.empty_cache()
        check()
        retry = replace(job, placement="stream", text_device="cpu" if job.text_device=="auto" else job.text_device)
        return _execute(retry, timeline, components, check, progress, preview,
                        retry_seconds=time.monotonic() - started)
    finally:
        try:
            gc.collect()
            torch.cuda.empty_cache()
        finally:
            GPU_LOCK.release()
