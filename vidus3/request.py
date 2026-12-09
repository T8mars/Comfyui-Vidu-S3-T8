"""UI-independent, GPU-free validation. Only supplied media can enter the pipeline."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from pathlib import Path
import json
import math
import re
import wave

from .engine.timeline import AvatarReferenceChange, parse_prompt_timeline
from .weights import MODELS

RESOLUTIONS = ("512", "384", "768", "360p", "480p", "540p", "720p", "1080p")
ASSETS = Path(__file__).parent / "assets"
LABEL = re.compile(r"<Image(\d+)>", re.I)


def media_file(path, label):
    if not path or not Path(path).is_file():
        raise ValueError(f"缺少{label}，请重新选择文件")
    return Path(path).resolve()


def example(model, root, output, duration=None):
    task, variant = model.split("-")
    prefix = ASSETS / (task + "_example")
    prompt = Path(str(prefix) + ("_prompt.json" if task == "avatar" else "_prompt.txt")).read_text(encoding="utf8")
    if task == "avatar":
        if duration is not None and duration > 30:
            raise ValueError("官方示例音频最多支持 30 秒")
        return Request(model, Path(root), Path(output), prompt, duration=30 if duration is None else duration,
                       image=ASSETS / "avatar_example_image.png", audio=ASSETS / "avatar_example_audio.wav")
    return Request(model, Path(root), Path(output), prompt, duration=duration, video=ASSETS / "editing_example_source.mp4",
                   references=(ASSETS / "editing_example_subject.webp", ASSETS / "editing_example_background.png"))


@dataclass(frozen=True)
class Request:
    model: str
    root: Path
    output: Path
    prompt: str
    image: Path | None = None
    audio: Path | None = None
    video: Path | None = None
    references: tuple[Path, ...] = ()
    events: tuple[AvatarReferenceChange, ...] = ()
    duration: float | None = None
    resolution: str = "512"
    seed: int = 42
    placement: str = "auto"
    attention: str = "auto"
    precision: str = "quantized"
    text_device: str = "auto"
    keep_audio: bool = False
    gpu: int = 0
    multi: bool = False
    debug: bool = False

    @property
    def task(self):
        return self.model.split("-")[0]

    @property
    def variant(self):
        return self.model.split("-")[1]

    def validate(self):
        if self.model not in MODELS or self.resolution not in RESOLUTIONS:
            raise ValueError("未知模型或分辨率")
        if self.placement not in ("auto", "stream", "resident", "compat") or self.text_device not in ("cpu", "cuda", "auto"):
            raise ValueError("无效的设备策略")
        if self.attention not in ("auto", "official", "sdpa", "cudnn", "sage_triton") or self.precision not in ("quantized", "bf16", "int6", "int4"):
            raise ValueError("无效的注意力或权重格式")
        if self.precision in ("int6", "int4") and (self.variant != "mini" or self.multi):
            raise ValueError("实验混合精度 INT6 / INT4 仅支持单卡 Mini，Pro 请选原生 W4A8")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("种子应为非负 63 位整数")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("请填写提示词或载入示例")
        duration = self.duration
        if duration is not None and (not math.isfinite(duration) or duration <= 0):
            raise ValueError("时长必须为正数")
        if self.output.suffix.lower() != ".mp4":
            raise ValueError("请选择 MP4 输出")
        for p in (self.output, self.output.with_suffix(".json")):
            if p.exists():
                raise FileExistsError(f"输出已存在，请换一个文件名 {p.name}")
        if self.task == "avatar":
            if self.video or self.references:
                raise ValueError("数字人请使用参考图时间轴")
            image = media_file(self.image, "首帧")
            audio = media_file(self.audio, "驱动音频")
            duration = 60.0 if duration is None else duration
            if duration < 1 or abs(duration*2 - round(duration*2)) > 1e-6:
                raise ValueError("数字人时长最少 1 秒，并以 0.5 秒为步长")
            import soundfile as sf
            info = sf.info(str(audio))
            if round(info.frames * 48000 / info.samplerate) < round(duration * 48000):
                allowed = math.floor(info.duration * 2) / 2
                raise ValueError(f"驱动音频太短，最长可选 {allowed:g} 秒")
            last = -1
            events = []
            for i, event in enumerate(self.events):
                start = event.start
                if type(start) not in (int, float) or not math.isfinite(start) or start < 0 or start <= last:
                    raise ValueError(f"第 {i+1} 个参考图事件时间需非负且严格递增")
                if len(event.images) > 3:
                    raise ValueError(f"第 {i+1} 个参考图事件最多 3 张")
                if start < duration:
                    events.append(AvatarReferenceChange(start, tuple(media_file(p, "参考图") for p in event.images)))
                last = start
            job = replace(self, image=image, audio=audio, duration=duration, events=tuple(events))
        else:
            if self.audio or self.image or self.events or len(self.references) > 2:
                raise ValueError("视频编辑只接受源视频和最多两张有序参考图")
            job = replace(self, video=media_file(self.video, "源视频"),
                          references=tuple(media_file(p, "参考图") for p in self.references))
        timeline = parse_prompt_timeline(self.prompt, duration if self.task == "avatar" else None)
        if self.task == "editing" and len(timeline) != 1:
            raise ValueError("离线视频编辑只支持一段静态提示词")
        if any(not s.prompt.strip() for s in timeline):
            raise ValueError("提示时间段不能为空")
        if self.task == "avatar":
            segment, event_idx, num_images = 0, 0, 0
            for tick in range(round(duration*2)):
                at = tick / 2
                while segment+1 < len(timeline) and timeline[segment+1].start <= at:
                    segment += 1
                entry = timeline[segment]
                if not entry.start <= at < entry.end:
                    raise ValueError(f"{at:g} 秒缺少动作提示，请检查时间轴")
                while event_idx < len(job.events) and job.events[event_idx].start <= at:
                    num_images = len(job.events[event_idx].images)
                    event_idx += 1
                check_labels(entry.prompt, num_images, at)
        else:
            check_labels(timeline[0].prompt, len(self.references), 0)
        from PIL import Image
        for p in ([job.image] if job.image else []) + list(job.references) + [p for ev in job.events for p in ev.images]:
            with Image.open(p) as img:
                img.verify()
        return job, timeline


def check_labels(prompt, count, at):
    for label in LABEL.findall(prompt):
        if not 1 <= int(label) <= count:
            raise ValueError(f"{at:g} 秒的 <Image{label}> 没有对应参考图，当前共 {count} 张")


def output_size(task, width, height, resolution):
    side = dict(zip(RESOLUTIONS, (512, 384, 768, 480, 640, 720, 960, 1440)))[resolution]
    scale = side / math.sqrt(width * height)
    align = round if task == "avatar" else int
    return tuple(max(1, align(n * scale / 16)) * 32 for n in (width, height))
