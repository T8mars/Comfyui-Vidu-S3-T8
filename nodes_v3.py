"""ComfyUI V3 nodes with typed inputs and explicit, lazy local inference."""
from __future__ import annotations
from dataclasses import dataclass
import gc
import json
import math
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

import folder_paths
from comfy_api.latest import ComfyExtension, io, ui, InputImpl, Types

from .vidus3 import weights
from .vidus3.request import Request, RESOLUTIONS, example
from .vidus3.engine.timeline import AvatarReferenceChange, parse_prompt_timeline
from .vidus3.inference import run, GPU_LOCK, publish_pair

CATEGORY = "T8star-Aix/Video/Vidu S3"
Model = io.Custom("VIDUS3_MODEL")
Track = io.Custom("VIDUS3_REFERENCE_TRACK")
FOLDER = "vidu_s3"
DEFAULT = "Vidu-S3"


def roots():
    paths = folder_paths.get_folder_paths(FOLDER) if FOLDER in folder_paths.folder_names_and_paths else []
    defaults = Path(folder_paths.models_dir) / DEFAULT
    all_paths = [defaults, *map(Path, paths)]
    local = Path(__file__).with_name("local_models.json")
    if local.is_file():
        try:
            shared = Path(json.loads(local.read_text(encoding="utf-8-sig"))["models"])
            if shared.is_absolute() and shared.is_dir():
                all_paths.insert(0, shared)
        except (ValueError, OSError, KeyError, TypeError):
            pass
    return {f"{i+1} · {p.name if i else DEFAULT}": p for i, p in enumerate(dict.fromkeys(p.resolve() for p in all_paths))}


@dataclass(frozen=True)
class ModelSelection:
    model: str
    root: Path
    placement: str = "auto"
    attention: str = "auto"
    text_device: str = "auto"
    precision: str = "quantized"
    multi: bool = False
    gpu: int = 0


def schema(name, title, inputs, outputs, **kwargs):
    return io.Schema(node_id="T8ViduS3" + name, display_name="Vidu S3 · " + title,
                     category=CATEGORY, inputs=inputs, outputs=outputs, **kwargs)


def combo(name, options, **kwargs):
    return io.Combo.Input(name, options=list(options), **kwargs)


def seed():
    return io.Int.Input("seed", default=42, min=0, max=2**53-1, control_after_generate=True)


def check():
    import comfy.model_management as mm
    mm.throw_exception_if_processing_interrupted()


class LoadModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("LoadModel", "加载模型 / Load Model", [
            combo("model", weights.MODELS),
            combo("directory", roots(), tooltip="ComfyUI/models/Vidu-S3 或 extra_model_paths.yaml 中的 vidu_s3"),
            combo("placement", ["auto", "stream", "resident", "compat"], tooltip="auto 优先常驻视频分支，stream 逐层卸载，resident 全量驻留，compat 兼容旧版调度 / Auto prioritizes video weights. Compat uses legacy placement."),
            combo("attention", ["auto", "sdpa", "official", "cudnn", "sage_triton"], advanced=True),
            combo("text_device", ["auto", "cpu", "cuda"], advanced=True),
            combo("precision", ["quantized", "bf16", "int6", "int4"], advanced=True, tooltip="quantized 使用原生 Mini INT8 或 Pro W4A8。int6 / int4 仅支持单卡 Mini，在内存中压缩中间层 MLP，可能影响画质。 / Experimental mixed precision for single-GPU Mini only. Uses the standard INT8 download."),
            combo("devices", ["single", "nccl-4"], advanced=True),
            io.Int.Input("gpu", default=0, min=0, max=63, advanced=True)
        ], [Model.Output(display_name="model")],
        description="按需加载。节点仅在生成时分配 GPU；不会下载模型、启动桌面程序或调用外部视频服务。")

    @classmethod
    def fingerprint_inputs(cls, directory=None, **kwargs):
        # The visible option can stay unchanged when local_models.json is edited.
        path = roots().get(directory)
        return str(path) if path is not None else None

    @classmethod
    def execute(cls, model, directory, placement="auto", attention="auto", text_device="auto",
                precision="quantized", devices="single", gpu=0):
        paths=roots()
        if directory not in paths or model not in weights.MODELS:
            raise ValueError("请选择已注册的模型目录或刷新节点列表")
        weights.export_precision(model, precision)
        if precision in ("int6", "int4") and devices != "single":
            raise ValueError("实验混合精度仅支持单卡 Mini / Choose single GPU for mixed precision")
        return io.NodeOutput(ModelSelection(model, paths[directory], placement, attention,
                                            text_device, precision, devices=="nccl-4", gpu))


class InspectModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Inspect", "模型检查与修复 / Model Manager", [
            Model.Input("model"), combo("action", ["check", "download", "verify-and-repair"])
        ], [Model.Output(display_name="model"), io.String.Output(display_name="report")],
        is_output_node=True, not_idempotent=True, description="检查不联网。下载和修复使用已登录的 Hugging Face 账号。")

    @classmethod
    def execute(cls, model, action):
        from comfy.utils import ProgressBar
        if action not in ("check","download","verify-and-repair"):
            raise ValueError("无效操作")
        if action != "check":
            import threading
            from concurrent.futures import ThreadPoolExecutor
            stop = threading.Event()
            total = weights.scan(model.root, model.model, model.precision)["total"]
            bar = ProgressBar(1000)
            counts = {}
            def receive(event):
                if event["stage"] != "error":
                    path=event["path"]
                    counts[path] = max(counts.get(path,0),event["bytes"])
            with ThreadPoolExecutor(1) as pool:
                future = pool.submit(weights.download, model.root, [model.model], precision=model.precision,
                                     stop=stop, notify=receive, verify=action=="verify-and-repair")
                try:
                    while not future.done():
                        check()
                        bar.update_absolute(min(999,int(sum(counts.copy().values()) / total * 1000)))
                        stop.wait(.25)
                    future.result()
                    bar.update_absolute(1000)
                finally:
                    stop.set()
        state = weights.scan(model.root, model.model, model.precision)
        text = json.dumps(state, ensure_ascii=False, indent=2)
        return io.NodeOutput(model, text, ui={"text": [text]})


class PromptTimeline(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Timeline", "动作时间轴 / Timeline", [
            io.String.Input("prompt", multiline=True, default="The person smiles softly."),
            io.Float.Input("start", default=0.0, min=0, max=86400, step=0.5),
            io.Float.Input("end", default=3.0, min=0.5, max=86400, step=0.5),
            io.String.Input("previous", optional=True, force_input=True),
        ], [io.String.Output(display_name="prompt")])

    @classmethod
    def execute(cls, prompt, start, end, previous=None):
        items = [] if not previous else [vars(s) for s in parse_prompt_timeline(previous)]
        if not prompt.strip():
            raise ValueError("提示词不能为空")
        items.append(dict(start=start,end=end,prompt=prompt))
        return io.NodeOutput(json.dumps([vars(s) for s in parse_prompt_timeline(items)],ensure_ascii=False))


class ReferenceEvent(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Reference", "数字人参考图事件 / Reference Event", [
            io.Float.Input("start", default=0.0, min=0, max=86400, step=.5),
            Track.Input("previous", optional=True),
            *(io.Image.Input(f"image{i}",optional=True) for i in range(1,4)),
        ], [Track.Output(display_name="references")], description="按时间顺序串联。每次替换全部图片，留空即清空。")

    @classmethod
    def execute(cls, start, previous=(), image1=None, image2=None, image3=None):
        if not math.isfinite(start) or start < 0 or (previous and start <= previous[-1][0]):
            raise ValueError("参考生效时间必须非负、严格递增")
        if (image1 is None and (image2 is not None or image3 is not None)) or (image2 is None and image3 is not None):
            raise ValueError("请从 Image1 起依次连线")
        return io.NodeOutput((*tuple(previous or ()),(start,tuple(x for x in (image1,image2,image3) if x is not None))))


def write_image(image, target):
    from PIL import Image
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] not in (3,4) or not all(image.shape[1:3]):
        raise ValueError("请为每个插槽提供一张 RGB 或 RGBA 图片，请先从批次中选择一张")
    if not image.isfinite().all().item():
        raise ValueError("图片包含无效像素，请换用有效的 RGB 或 RGBA 图片")
    arr = image[0].detach().float().clamp(0,1).mul(255).round().byte().cpu().numpy()
    Image.fromarray(arr).save(target)
    return target


def write_audio(audio, target):
    import soundfile as sf
    value = audio["waveform"]
    if value.ndim != 3 or value.shape[0] != 1 or value.shape[1] not in (1,2):
        raise ValueError("数字人需要一条单声道或双声道音频")
    rate=int(audio["sample_rate"])
    if rate<=0 or not value.shape[2] or not value.isfinite().all().item():
        raise ValueError("音频为空、采样率无效或包含非有限数值")
    sf.write(str(target),value[0].detach().cpu().float().T.numpy(),rate,subtype="FLOAT")
    return target


def write_video(video, target):
    if isinstance(video, InputImpl.VideoFromFile):
        get_trim = getattr(video, "get_active_trim_window", None)
        get_crop = getattr(video, "get_active_crop_rect", None)
        # Some hosts support cropping but only expose it through save_to().
        if callable(get_trim) and callable(get_crop) and get_trim() == (0, 0) and not get_crop():
            source = video.get_stream_source()
            if isinstance(source, str) and Path(source).is_file():
                return Path(source)
    video.save_to(str(target),format=Types.VideoContainer("mp4"),codec=Types.VideoCodec("h264"))
    return target


def execute_video(model, temp, prompt, duration, resolution, seed_value, **inputs):
    from comfy.utils import ProgressBar
    bar=ProgressBar(1000)
    stages={"preflight":(0,30), "prepare_inputs":(30,180), "text":(40,160), "encode_pixels":(180,260),
            "backbone":(260,670), "refiner_decode_feedback":(670,960), "save":(960,1000)}
    if model.precision in ("int6", "int4"):
        stages.update(quantize=(260,350), backbone=(350,670))
    def progress(stage,n,total):
        check()
        if stage in stages:
            a,b=stages[stage]
            if stage == "backbone" and total == 1 and n == 0:
                a = 260
            bar.update_absolute(a + int((b-a)*n/max(total,1)))
    dest=Path(folder_paths.get_temp_directory()) / "vidus3" / (uuid4().hex+".mp4")
    job=Request(**vars(model),output=dest,prompt=prompt,duration=duration,resolution=resolution,seed=seed_value,**inputs)
    report=run(job,check=check,progress=progress)
    return io.NodeOutput(InputImpl.VideoFromFile(str(dest)),json.dumps(report,ensure_ascii=False))


def render_outputs():
    return [io.Video.Output(display_name="video"),io.String.Output(display_name="report")]


class Avatar(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Avatar", "数字人 / Avatar", [
            Model.Input("model"),io.Image.Input("portrait"),io.Audio.Input("audio"),
            io.String.Input("prompt",multiline=True,default="The speaker looks into the camera and smiles naturally."),
            io.Float.Input("duration",default=3,min=1,max=86400,step=.5),combo("resolution",RESOLUTIONS),seed(),
            Track.Input("references",optional=True),
        ],render_outputs())

    @classmethod
    def execute(cls,model,portrait,audio,prompt,duration,resolution,seed,references=()):
        if not model.model.startswith("avatar-"):
            raise ValueError("请在加载模型中选择 avatar-mini 或 avatar-pro")
        with tempfile.TemporaryDirectory(prefix="vidus3-avatar-") as td:
            root=Path(td)
            events=tuple(AvatarReferenceChange(t,tuple(write_image(im,root/f"{i}-{j}.png") for j,im in enumerate(images)))
                         for i,(t,images) in enumerate(references or ()))
            return execute_video(model,root,prompt,duration,resolution,seed,events=events,
                                 image=write_image(portrait,root/"portrait.png"),audio=write_audio(audio,root/"drive.wav"))


class Editing(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Editing", "视频编辑 / Editing", [
            Model.Input("model"),io.Video.Input("video"),
            io.String.Input("prompt",multiline=True,default="Change the background to a sunlit garden. Preserve the subject and motion."),
            io.Float.Input("duration",default=0,min=0,max=86400,step=.5,tooltip="0 = 全片 / Full clip"),
            combo("resolution",RESOLUTIONS),seed(),io.Boolean.Input("keep_audio",default=False),
            io.Image.Input("image1",optional=True),io.Image.Input("image2",optional=True)
        ],render_outputs())

    @classmethod
    def execute(cls,model,video,prompt,duration,resolution,seed,keep_audio=False,image1=None,image2=None):
        if not model.model.startswith("editing-"):
            raise ValueError("请在加载模型中选择 editing-mini 或 editing-pro")
        if image1 is None and image2 is not None:
            raise ValueError("请先连接 Image1")
        with tempfile.TemporaryDirectory(prefix="vidus3-edit-") as td:
            root=Path(td)
            refs=tuple(write_image(im,root/f"ref{i}.png") for i,im in enumerate((image1,image2)) if im is not None)
            return execute_video(model,root,prompt,duration or None,resolution,seed,
                                 video=write_video(video,root/"source.mp4"),references=refs,keep_audio=keep_audio)


class Example(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Example","官方示例 / Example",[],[
            io.Image.Output(display_name="portrait"),io.Audio.Output(display_name="audio"),
            io.String.Output(display_name="avatar_prompt"),io.Video.Output(display_name="source"),
            io.Image.Output(display_name="subject"),io.Image.Output(display_name="background"),
            io.String.Output(display_name="editing_prompt")])

    @classmethod
    def execute(cls):
        import numpy as np
        import torch
        import soundfile as sf
        from PIL import Image
        a=example("avatar-mini",".","unused.mp4")
        e=example("editing-mini",".","unused.mp4")
        def image(path):
            with Image.open(path) as im:
                return torch.from_numpy(np.asarray(im.convert("RGB"),dtype=np.float32)/255).unsqueeze(0)
        wave,rate=sf.read(a.audio,dtype="float32",always_2d=True)
        return io.NodeOutput(image(a.image),dict(waveform=torch.from_numpy(wave.T.copy()).unsqueeze(0),sample_rate=rate),
                             a.prompt,InputImpl.VideoFromFile(str(e.video)),image(e.references[0]),image(e.references[1]),e.prompt)


class Save(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Save", "保存视频与报告 / Save", [
            io.Video.Input("video"),io.String.Input("report",force_input=True),
            io.String.Input("filename_prefix",default="ViduS3/Result")
        ], [io.Video.Output(display_name="video")],is_output_node=True)

    @classmethod
    def execute(cls, video, report, filename_prefix):
        detail=json.loads(report)
        if not isinstance(detail,dict) or detail.get("status")!="passed":
            raise ValueError("请连接本次推理的报告")
        output=Path(folder_paths.get_output_directory()).resolve()
        dest,name,counter,sub,_=folder_paths.get_save_image_path(filename_prefix,str(output),*video.get_dimensions())
        if not Path(dest).resolve().is_relative_to(output):
            raise ValueError("输出超出 ComfyUI 输出目录")
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            summary=Path(tmp)/"report.json"
            summary.write_text(json.dumps(detail,indent=2,ensure_ascii=False),encoding="utf8")
            src=write_video(video,Path(tmp)/"out.mp4")
            while True:
                check()
                path=Path(dest)/f"{name}_{counter:05}_.mp4"
                if not path.resolve().is_relative_to(output):
                    raise ValueError("输出超出 ComfyUI 输出目录")
                try:
                    publish_pair(src,summary,path,check=check)
                    break
                except FileExistsError:
                    counter+=1
        return io.NodeOutput(InputImpl.VideoFromFile(str(path)),ui=ui.PreviewVideo([ui.SavedResult(path.name,sub,io.FolderType.output)]))


class Release(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Release","释放显存 / Release",[io.Video.Input("after", optional=True)],
                      [io.String.Output(display_name="status")],is_output_node=True,not_idempotent=True)

    @classmethod
    def execute(cls,after=None):
        import torch
        if not GPU_LOCK.acquire(blocking=False):
            raise RuntimeError("Vidu 正在处理，请先停止当前任务")
        try:
            # Avoid importing transformers just to clear an unused prompt cache.
            import sys
            cache = sys.modules.get(f"{__package__}.vidus3.engine.text_encoder.cache")
            if cache is not None:
                cache.offline.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            GPU_LOCK.release()
        return io.NodeOutput("已释放 Vidu S3 空闲缓存",ui={"text":["已释放 Vidu S3 空闲缓存"]})


class Live(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return schema("Live","实时会话 / Live",[
            Model.Input("model"),combo("resolution",["384","512","768","360p","480p","540p","720p","1080p"]),
            io.Int.Input("seed",default=42,min=0,max=2**53-1)
        ],[io.Custom("VIDUS3_SESSION").Output(display_name="session"),io.String.Output(display_name="status")],
        is_output_node=True,not_idempotent=True,description="执行以创建面板，进入后再开启采集设备。模型始终由 ComfyUI 进程运行。")

    @classmethod
    def execute(cls,model,resolution="384",seed=42):
        from .live_host import issue
        if model.multi:
            raise ValueError("实时节点使用单卡推理，请在加载模型节点把 devices 设为 single")
        ticket=issue(model,resolution,seed)
        status=f"{model.model} · 点击打开实时面板，尚未启用采集"
        return io.NodeOutput(ticket,status,ui={"vidu_live":[ticket],"text":[status]})


NODES=[LoadModel, InspectModel, PromptTimeline, ReferenceEvent, Avatar, Editing, Example, Save, Release, Live]


class ViduExtension(ComfyExtension):
    async def on_load(self):
        folder_paths.add_model_folder_path(FOLDER,str(Path(folder_paths.models_dir)/DEFAULT))
        from server import PromptServer
        from .live_host import register
        register(getattr(PromptServer,"instance",None))

    async def get_node_list(self):
        return NODES


async def comfy_entrypoint():
    return ViduExtension()
