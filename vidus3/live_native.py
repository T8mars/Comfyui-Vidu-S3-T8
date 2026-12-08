"""In-process live workers. No external engine, subprocess, RPC, or service ports."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import gc
import queue
import threading

from .inference import GPU_LOCK, validate_model
from .request import Request


def mark(frames):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    a=np.asarray(frames)
    if not a.flags.writeable:
        a=a.copy()
    h,w=a.shape[1:3]
    font=ImageFont.load_default(size=max(12,min(28,w//52)))
    label="AI-generated"
    x0,y0,x1,y1=font.getbbox(label)
    badge=Image.new("RGB",(x1-x0+14,y1-y0+10),(22,22,24))
    ImageDraw.Draw(badge).text((7-x0,5-y0),label,font=font,fill="white")
    if h>badge.height+8 and w>badge.width+8:
        a[:,h-badge.height-8:h-8,8:badge.width+8]=np.asarray(badge)
    return a


class DeviceRuntime:
    def __init__(self,job,preset):
        self.job=job
        self.preset=int(preset)
        self.variant=job.variant
        self.media=None
        self.guard=threading.RLock()
        self.cancel=threading.Event()
        self.resources={}
        self.owner=False
        self.closed=False
        self.video=None
        self.encoder=None
        self.raw_preview=False
        from .engine.text_encoder.cache import CaptionCache
        self.caption_cache=CaptionCache()

    def check(self):
        if self.cancel.is_set() or self.closed:
            raise InterruptedError("实时会话已结束")

    def healthy(self):
        return not self.closed

    def _raise_if_dead(self):
        if self.closed:
            raise RuntimeError("实时会话已关闭")

    @contextmanager
    def device(self):
        import torch
        from .engine.placement import running,Policy
        with self.guard:
            self.check()
            if not self.owner:
                self.paths=validate_model(self.job)
                if not torch.cuda.is_available() or self.job.gpu>=torch.cuda.device_count():
                    raise RuntimeError("未检测到所选 CUDA 设备")
                if not GPU_LOCK.acquire(blocking=False):
                    raise RuntimeError("视频模型正被占用，请先结束生成任务或其他会话")
                self.owner=True
            try:
                device=torch.device("cuda",self.job.gpu)
                # The second stage sees the first stage's allocations. Re-evaluate the
                # available memory for each model, keeping room for KV and feedback.
                mode=self.job.placement
                if self.job.attention=="official" and not self.resources:
                    from .engine.transformer.modules.attention import validate_official
                    validate_official(device,self.job.task)
                with torch.cuda.device(device),torch.inference_mode(),running(Policy(mode,self.check,attention=self.job.attention,live=True,precision=self.job.precision,
                        window_tokens=19 * ((self.preset + 15) // 16) * ((self.preset + 15) // 16 + 1))):
                    yield device
            except BaseException:
                self.clear()
                raise

    def caption(self,caption):
        from .engine.text_encoder import T5GemmaTextEncoder
        if not isinstance(caption,str) or not caption.strip():
            raise ValueError("请输入动作或编辑提示")
        from .engine.placement import active
        from .engine.text_encoder.cache import encode_prompts
        device="cuda" if self.job.text_device=="cuda" else "cpu"
        return encode_prompts(self.job.root/"local/text_encoder", device, [caption],
                              T5GemmaTextEncoder, active.get(), cache=self.caption_cache)[0]

    def clear(self):
        with self.guard:
            try:
                if self.encoder:
                    encoder,self.encoder=self.encoder,None
                    encoder.close()
            finally:
                self.resources.clear()
                self.caption_cache.clear()
                if self.owner:
                    import torch
                    try:
                        gc.collect()
                        torch.cuda.empty_cache()
                    finally:
                        self.owner=False
                        GPU_LOCK.release()

    def close(self):
        self.closed=True
        self.cancel.set()
        self.clear()

    def configuration(self):
        import yaml
        path=Path(__file__).parent/"configs/engine"/(self.job.task+("_mini" if self.job.variant=="mini" else "")+"_infer.yaml")
        cfg=yaml.safe_load(path.read_text(encoding="utf8"))
        root=self.job.root
        cfg.update(seed=self.job.seed,warmup_graph=False)
        cfg["resolution"]["backbone"]=self.preset
        cfg["video_vae"]["path"]=str(root/"local/video_vae")
        cfg["lightvae"]["path"]=str(root)
        cfg["text_encoder"].update(path=str(root/"local/text_encoder"),pipeline_parallel=False)
        from .weights import export_precision
        cfg["transformer"].update(path=str(root),subfolder=self.job.model+"/backbone/"+export_precision(self.job.model,self.job.precision))
        if self.job.precision=="bf16":
            cfg["transformer"]["gemm_backend"]="bf16"
        cfg["refiner"]["path"]=str(root)
        cfg.setdefault("rtmp",{}).update(enabled=False,host="127.0.0.1")
        return cfg


class NativeEditing(DeviceRuntime):
    def _front(self,device):
        from .engine.runtime.editing import EditingFront
        if "front" not in self.resources:
            self.resources["front"]=EditingFront(self.configuration(),device,None)
        return self.resources["front"]

    def encode_caption(self,caption):
        with self.device():
            return self.caption(caption)

    def encode_reference(self,width,height,pixels):
        with self.device() as device:
            return self._front(device).execute(dict(kind="reference",width=width,height=height,pixels=pixels))["latent"]

    def start_session(self,width,height,condition,warmup=False):
        from .engine.runtime.editing import EditingBackbone
        with self.device() as device:
            if "backbone" not in self.resources:
                self.resources["backbone"]=EditingBackbone(self.configuration(),device,None)
            self.width,self.height=width,height
            opts=dict(kind="start",width=width,height=height,warmup=False)
            self._front(device).execute(opts)
            self.resources["backbone"].execute(dict(**opts,condition=condition))

    def encode(self,source,slot):
        with self.device() as device:
            return self._front(device).execute(dict(kind="encode",pixels=source))

    def generate(self,latent,slot):
        with self.device():
            return self.resources["backbone"].execute(dict(kind="generate",latent=latent))

    def refine(self,latent,slot):
        import numpy as np
        with self.device() as device:
            out=self._front(device).execute(dict(kind="refine",latent=latent))
            if self.raw_preview:
                out["pixels"]=mark(np.frombuffer(out["pixels"],np.uint8).reshape(-1,self.height*2,self.width*2,3)).tobytes()
            return out

    def finish(self):
        self.clear()


class NativeAvatar(DeviceRuntime):
    def __init__(self,job,preset):
        super().__init__(job,preset)
        self.packets=queue.Queue(maxsize=512)
        self.backbone_preset=preset
        self.audio_aac=False
        self.prompt="A person talking."
        self.prepared={}
        self.references={}
        self.reference_inputs=()
        self.pending=[]
        self.revision=0
        self.frame=0
        self.index=0
        self.start=0
        self.queue_revision=0
        self.muted=False
        self.head=self.feedback=self.previous=None

    def enqueue(self,header,payload=None):
        if self.closed:
            return
        self.packets.put((header,payload or b""),timeout=5)

    def next_media(self,timeout=None):
        try:
            return self.packets.get(timeout=timeout)
        except queue.Empty:
            return None

    def media_pending(self):
        return not self.packets.empty()

    def _load(self,device):
        from .engine.runtime import backbone as bb
        from .engine.video_vae.wvae import WVAEProcessor
        from .engine.transformer import build_vidu_s3_model
        root=self.job.root
        cfg=self.configuration()
        r=self.resources
        if r:
            return
        vae=WVAEProcessor(str(root/"local/video_vae/Wan2.2_VAE.pth"),parallel=False,use_light_decoder=True,
                          studentPath=str(root/"lightvae/decoder.safetensors"),pruning_rate=.75,use_ema=True,
                          decoder_only=False,dtype="bf16")
        vae.initialize()
        r.update(vae=vae,dac=bb.DacAudioVAE.from_config({"path":str(root/"audio_vae"),"device":"cpu","dtype":"fp32"}),
                 speech=bb.Wav2Vec2Encoder(str(root/"local/wav2vec"),device="cpu",dtype="bf16"))
        r["backbone"]=bb._load_backbone(cfg["transformer"],cfg.get("timesteps"),device)
        r["refiner"]=build_vidu_s3_model(dict(cfg["refiner"],role="refiner",device=device,cp_group=None),task="avatar")

    def _image(self,device,width,height,pixels,geometry=None):
        from .engine.runtime.front import _image_tensor
        vae=self.resources["vae"]
        image=_image_tensor(pixels,width,height,geometry or (height,width),device,vae.dtype)
        return vae.encode_single_image(image).transpose(1,2)

    def session_start(self,first_frame,width,height,prompt=None,prompt_revision=0,*,encode=True):
        import torch
        from .engine.runtime import backbone as bb
        from .engine.runtime.contracts import model_resolution,AVATAR_FPS
        from .engine.runtime.package_encoder import PackageEncoder
        with self.device() as device:
            self.muted=False
            self.frame=self.index=self.start=self.queue_revision=0
            self.revision=prompt_revision
            self.prepared.clear()
            self.references.clear()
            self.reference_inputs=()
            self.pending.clear()
            embedding=self.caption(bb._caption(prompt or self.prompt))
            self._load(device)
            self.geometry=model_resolution(width,height,self.preset)
            high=tuple(n*2 for n in self.geometry)
            low=self._image(device,width,height,first_frame,self.geometry)
            self.feedback=self._image(device,width,height,first_frame,high)
            self.previous=torch.zeros(1,2,bb.HEAD_SAMPLES)
            r=self.resources
            audio,speech=bb._audio_condition(r["dac"],r["speech"],self.previous,None)
            self.head=r["backbone"].infer(bb.ViduS3AvatarBackboneRequest(
                prompt=embedding[0].to(device),prompt_mask=embedding[1].to(device),
                audio_ref=audio.to(device),speech_cond=speech.to(device),resolution=self.geometry,
                cond_video_latent=low,seed=self.job.seed,mode="prefill")).video_latent
            owner=self
            class Encoder(PackageEncoder):
                def _send(self,header,payload=None):
                    owner.enqueue(header,payload)
            if encode:
                self.encoder=Encoder(None,threading.Lock(),width=high[1],height=high[0],fps=AVATAR_FPS,audio_aac=self.audio_aac)
            return dict(width=high[1],height=high[0],fps=AVATAR_FPS)

    def update_prompt(self,prompt,revision,*,received_ns=None):
        from .engine.runtime.backbone import _caption
        with self.device():
            self.pending.append((self.caption(_caption(prompt)),dict(kind="prompt.applied",revision=revision)))

    def prepare_reference(self,preparation_id,ref_id,content_type,payload):
        from .engine.runtime.references import reference_pixels
        from .engine.runtime.backbone import _reference_key
        with self.device() as device:
            img=reference_pixels(content_type,payload,self.preset)
            if len(self.prepared)>=12:
                self.prepared.pop(next(iter(self.prepared)))
            self.prepared[ref_id]=(_reference_key(img),self._image(device,*img))
            self.enqueue(dict(kind="reference.prepared",preparation_id=preparation_id,reference_id=ref_id,ok=True))

    def discard_prepared_reference(self,ref_id):
        with self.guard:
            self.prepared.pop(ref_id,None)

    def update_references(self,batch):
        from .engine.runtime.references import reference_pixels
        from .engine.runtime.backbone import _reference_key,_caption
        with self.device() as device:
            available=self.references.copy()
            for ref_id,(mime,payload) in batch.images.items():
                img=reference_pixels(mime,payload,self.preset)
                old=self.prepared.get(ref_id)
                available[ref_id]=old[1] if old and old[0]==_reference_key(img) else self._image(device,*img)
            updated={k:available[k] for k in batch.active_ids}
            embedding=self.caption(_caption(batch.prompt))
            if tuple(updated) != tuple(self.references) or any(updated[k] is not self.references[k] for k in updated):
                self.reference_inputs=tuple(updated.values())
            self.references=updated
            self.queue_revision=batch.queue_revision
            event=dict(kind="reference.applied",revision=batch.revision,queue_revision=batch.queue_revision,
                       active_reference_ids=batch.active_ids,evicted_reference_ids=batch.removed_ids)
            self.pending.append((embedding,event))

    def audio(self,pcm,pts_ms):
        import torch
        import torch.nn.functional as F
        from .engine.runtime import backbone as bb
        from .engine.runtime.front import _waveform_bytes
        from .engine.transformer import ViduS3AvatarRefinerRequest
        from .engine.runtime.contracts import AVATAR_FPS
        if len(pcm)!=bb.AVATAR_CHUNK_BYTES:
            raise ValueError("音频帧应为 0.5 秒的 24 kHz 单声道 PCM")
        with self.device() as device:
            r=self.resources
            wave=bb._waveform(pcm)
            audio,speech=bb._audio_condition(r["dac"],r["speech"],wave,self.previous)
            self.previous=wave
            hidden,mask=self.pending[-1][0] if self.pending else (None,None)
            latent=r["backbone"].infer(bb.ViduS3AvatarBackboneRequest(
                prompt=hidden.to(device) if hidden is not None else None,
                prompt_mask=mask.to(device) if mask is not None else None,
                audio_ref=audio.to(device),speech_cond=speech.to(device),resolution=self.geometry,
                seed=self.job.seed,references=self.reference_inputs,cache_references=True,mode="decode")).video_latent
            if self.head is not None:
                latent=torch.cat((self.head,latent),dim=2)
                self.head=None
            refined=r["refiner"].infer(ViduS3AvatarRefinerRequest(
                video_latent=latent,audio_ref=audio.to(device),reference_latent=self.feedback,
                latent_start=self.start,seed=self.job.seed)).video_latent
            frames=r["vae"].streaming_decode_chunk(refined[0])
            self.feedback=r["vae"].encode_single_image(frames[-1:]).transpose(1,2)
            self.start+=latent.shape[2]
            for _,event in self.pending:
                self.enqueue(dict(**event,chunk_seq=self.index))
            self.pending.clear()
            pixels=r["vae"].diff_to_uint8_pixels(frames)
            if not self.encoder:
                pixels=mark(pixels)
            stamp=round(self.frame*1000/AVATAR_FPS)
            if self.encoder:
                self.encoder.submit_video(pixels,self.frame,self.index,stamp)
                lead=0 if self.index else bb.AVATAR_AUDIO_RATE//AVATAR_FPS
                self.encoder.submit_audio(_waveform_bytes(F.pad(wave[0],(lead,0))),self.index,stamp)
            self.frame+=len(pixels)
            self.index+=1
            self.enqueue(dict(kind="frame_tap",pts_ms=round((self.frame-1)*1000/AVATAR_FPS),
                              queue_revision=self.queue_revision,frame_index=self.frame-1,
                              width=pixels.shape[2],height=pixels.shape[1]),pixels[-1].tobytes())
            return pixels

    def interrupt(self):
        with self.guard:
            self.pending.clear()
            while self.media_pending():
                self.next_media(.001)

    def clear(self):
        with self.guard:
            self.head=self.feedback=self.previous=None
            self.references.clear()
            self.reference_inputs=()
            self.prepared.clear()
            self.pending.clear()
            super().clear()

    def reset(self):
        self.clear()
        self.interrupt()
        return {"kind":"reset_ack"}

    def finish(self):
        self.clear()
        return {"kind":"done"}
