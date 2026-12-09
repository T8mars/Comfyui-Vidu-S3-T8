"""ASGI user interface mounted on the owning host. All video inference stays in Python."""
from __future__ import annotations

import asyncio
import base64
from contextlib import AsyncExitStack, suppress
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time
from urllib.parse import parse_qs

from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.websockets import WebSocket, WebSocketDisconnect

from . import transport, weights
from .request import Request
from .live_native import NativeAvatar, NativeEditing

BASE=Path(__file__).parent
PRESETS={"384":384,"512":512,"768":768,"360p":480,"480p":640,"540p":720,"720p":960,"1080p":1440}


def decode_image(item):
    from PIL import Image, ImageOps
    if not isinstance(item, str) or len(item) > 12*1024**2:
        raise ValueError("请选择不超过 8 MiB 的有效图片")
    data=base64.b64decode(item.split(",",1)[-1],validate=True)
    if not 0<len(data)<=8*1024**2:
        raise ValueError("各图片须小于 8 MiB")
    with Image.open(io.BytesIO(data)) as source:
        if source.format not in ("PNG","WEBP","JPEG") or source.width*source.height>32*1024**2:
            raise ValueError("请使用不超过 3200 万像素的 PNG、JPG 或 WebP")
        im=ImageOps.exif_transpose(source).convert("RGB")
        im.thumbnail((2048,2048))
        buff=io.BytesIO()
        im.save(buff,"JPEG",quality=95)
        return im,buff.getvalue()


def prepare_settings(runtime,message,initial):
    from .engine.runtime.contracts import model_resolution
    from .request import check_labels
    from PIL import UnidentifiedImageError
    prompt=message.get("prompt")
    images=message.get("images",[])
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>16000:
        raise ValueError("请填写 1–16000 字符的提示词")
    if not isinstance(images,list) or len(images)>(3 if runtime.job.task=="avatar" else 2):
        raise ValueError("参考图数量超出当前模型的限制")
    check_labels(prompt,len(images),0)
    try:
        refs=[decode_image(s)[1] for s in images]
        portrait=decode_image(message.get("portrait"))[0] if initial and runtime.job.task=="avatar" else None
    except (UnidentifiedImageError,OSError) as exc:
        raise ValueError("不能读取选中的图片") from exc
    if runtime.job.task=="avatar":
        return prompt.strip(),refs,portrait
    width,height=message.get("width"),message.get("height")
    if type(width) is not int or type(height) is not int or min(width,height)<16 or max(width,height)>8192 or max(width,height)>min(width,height)*4:
        raise ValueError("视频尺寸或宽高比超出支持范围")
    h,w=model_resolution(width,height,runtime.preset)
    return prompt.strip(),refs,(w,h)


def apply_inputs(runtime,message,initial=False,*,prepared=None):
    from .engine.runtime.references import ReferenceBatch,reference_pixels
    prompt,refs,geometry=prepare_settings(runtime,message,initial) if prepared is None else prepared
    if runtime.job.task=="avatar":
        if initial:
            img=geometry
            geometry=runtime.session_start(img.tobytes(),img.width,img.height,prompt,encode=False)
        if refs or runtime.references:
            revision=runtime.queue_revision+1
            items={f"{revision}-{i}":("image/jpeg",data) for i,data in enumerate(refs)}
            runtime.update_references(ReferenceBatch(revision,revision,tuple(items),tuple(runtime.references),items,prompt))
        elif not initial:
            runtime.update_prompt(prompt,runtime.index+1)
        return geometry
    w,h=geometry
    condition=runtime.encode_caption(prompt)
    for data in refs:
        condition+= (runtime.encode_reference(*reference_pixels("image/jpeg",data,runtime.preset)),)
    runtime.start_session(w,h,condition)
    return dict(width=w*2,height=h*2,fps=24)


def generate(runtime,data,first):
    import numpy as np
    from PIL import Image
    if runtime.job.task=="avatar":
        frames=runtime.audio(data,runtime.index*500)
        while runtime.media_pending():
            runtime.next_media(.01)
    else:
        n=1 if first else 4
        if len(data)!=runtime.width*runtime.height*3*n:
            raise ValueError("视频帧尺寸或数量不符")
        source=runtime.encode(data,0)
        output=runtime.generate(source["latent"],0)
        pixels=runtime.refine(output["latent"],0)["pixels"]
        frames=np.frombuffer(pixels,dtype=np.uint8).reshape(n,runtime.height*2,runtime.width*2,3)
    result=[]
    for frame in frames:
        runtime.check()
        buf=io.BytesIO()
        Image.fromarray(frame).save(buf,"JPEG",quality=90)
        result.append(buf.getvalue())
    return result


def safe_message(exc):
    msg=str(exc) or type(exc).__name__
    return re.sub(r"https?://\S+|(?:sk-|hf_)[\w.-]+","[redacted]",msg)[:520]


class LiveHub:
    def __init__(self,job,*,allow_model=True,root_provider=None):
        self.job=job
        self.root_provider=root_provider
        self.allow_model=allow_model
        self.guard=threading.RLock()
        self.manual_runtime=None
        self.manual_stop=None
        self.busy=False
        self.network=False
        self.director=None
        self.server=None
        self.director_stack=AsyncExitStack()
        self.engine_stack=AsyncExitStack()
        self.start_lock=asyncio.Lock()
        self.director_lock=asyncio.Lock()
        self.closed=False
        self.last_seen=time.monotonic()
        self.sockets=0
        self.generation=0
        self.urlkey=secrets.token_urlsafe(24)

    def runtime(self):
        job=self.job
        if self.root_provider:
            job=replace(job,root=Path(self.root_provider()))
        return (NativeAvatar if job.task=="avatar" else NativeEditing)(job,PRESETS[job.resolution])

    def models(self,payload=None):
        with self.guard:
            if payload:
                name=payload["model"]
                if name not in weights.MODELS:
                    return 400,{"code":"invalid_model"}
                if self.busy or self.sockets:
                    return 409,{"code":"model_busy"}
                if name!=self.job.model:
                    if not self.allow_model:
                        return 409,{"code":"select_in_node","message":"请在加载模型节点中切换模型并重新执行"}
                    path=self.root_provider() if self.root_provider else self.job.root
                    precision=self.job.precision
                    if name.endswith("-pro") and precision in ("int4","int6"):
                        precision="quantized"
                    if not weights.scan(path,name,precision)["ready"]:
                        return 409,{"code":"missing_weights","message":"请先补齐所选模型权重","active_model":self.job.model}
                    self.job=replace(self.job,model=name,precision=precision)
            models=[dict(id=m,task=m.split("-")[0],variant=m.split("-")[1],label=m.replace("-"," ").title()) for m in weights.MODELS]
            return 200,dict(models=models,active_model=self.job.model,target_model=None,status="ready",
                            busy=bool(self.busy or self.sockets),error=None,can_switch=self.allow_model)

    async def engine(self):
        async with self.start_lock:
            if self.closed or (transport.current.get() is self and not self.network):
                raise RuntimeError("实时会话已关闭")
            if self.server and self.server.supervisor.job.model==self.job.model:
                return self.server
            await self.end_engine()
            from .engine.apps.video_server import VideoServer
            from .engine.apps.editing_server import EditingServer
            import yaml
            runtime=self.runtime()
            cfg=runtime.configuration()
            # User-provided moderation/RTMP settings stay local. Never enable public streaming implicitly.
            if self.network and os.getenv("VIDUS3_LIVE_CONFIG"):
                user=yaml.safe_load(Path(os.environ["VIDUS3_LIVE_CONFIG"]).read_text(encoding="utf8"))
                if user is None:
                    user={}
                if not isinstance(user,dict):
                    raise ValueError("VIDUS3_LIVE_CONFIG 应为 YAML 配置映射")
                for key in ("rtmp","yidun","http_flv","analysis","media"):
                    if key in user:
                        cfg[key]=user[key]
            with tempfile.TemporaryDirectory(prefix="vidus3-config-") as folder:
                path=Path(folder)/"worker.yaml"
                path.write_text(yaml.safe_dump(cfg),encoding="utf8")
                engine=(VideoServer if self.job.task=="avatar" else EditingServer)(path,supervisor=runtime)
            engine.ready=True
            engine.loop=asyncio.get_running_loop()
            if runtime.job.task=="avatar":
                runtime.audio_aac=engine.flv_enabled
            await self.engine_stack.enter_async_context(engine.app.router.lifespan_context(engine.app))
            self.server=engine
            return engine

    async def end_engine(self):
        if self.server:
            old=self.server
            self.server=None
            old.supervisor.cancel.set()
            try:
                await self.engine_stack.aclose()
            finally:
                await asyncio.to_thread(old.supervisor.close)
            self.engine_stack=AsyncExitStack()

    async def end_network(self):
        self.network=False
        async with self.start_lock:
            await self.end_engine()
        async with self.director_lock:
            if self.director:
                await self.director_stack.aclose()
                self.director_stack=AsyncExitStack()
                self.director=None

    async def director_app(self):
        async with self.director_lock:
            if not self.network:
                return None
            if self.director is None:
                from .director.service import serve
                application=serve.new_app()
                await self.director_stack.enter_async_context(serve.lifespan(application))
                self.director=application
            return self.director

    async def close(self):
        self.closed=True
        if self.manual_runtime:
            self.stop_manual()
            await asyncio.to_thread(self.manual_runtime.close)
        await self.end_network()

    def stop_manual(self):
        if self.manual_runtime:
            self.manual_runtime.cancel.set()
        if self.manual_stop:
            self.manual_stop.set()

    async def read_local(self,ws,inbox,stop):
        """Keep disconnect and Stop observable while the GPU worker is busy."""
        try:
            while not stop.is_set():
                msg=await ws.receive()
                self.last_seen=time.monotonic()
                if msg["type"]=="websocket.disconnect":
                    return
                text=msg.get("text")
                if text is not None and len(text)<=1024:
                    with suppress(ValueError):
                        command=json.loads(text)
                        if isinstance(command,dict) and command.get("type")=="stop":
                            return
                try:
                    inbox.put_nowait(msg)
                except asyncio.QueueFull as error:
                    raise ValueError("实时输入尚未处理，请等待当前批次结束") from error
        finally:
            self.stop_manual()

    async def local(self,ws):
        await ws.accept()
        if self.busy or self.sockets or self.network:
            await ws.send_json(dict(type="error",detail="请先结束当前会话"))
            await ws.close(1008)
            return
        self.busy=True
        self.generation+=1
        runtime=None
        reader=None
        self.manual_stop=stop=asyncio.Event()
        stopped=asyncio.create_task(stop.wait())
        try:
            runtime=self.manual_runtime=self.runtime()
            runtime.raw_preview=True
            inbox=asyncio.Queue(maxsize=4)
            reader=asyncio.create_task(self.read_local(ws,inbox,stop))
            first=True
            ready=False
            await ws.send_json({"type":"connected","model":self.job.model,"generation":self.generation})
            while not self.closed and not stop.is_set():
                incoming=asyncio.create_task(inbox.get())
                try:
                    done,_=await asyncio.wait((incoming,stopped),return_when=asyncio.FIRST_COMPLETED)
                    if stopped in done:
                        break
                    msg=incoming.result()
                finally:
                    if not incoming.done():
                        incoming.cancel()
                        with suppress(asyncio.CancelledError):
                            await incoming
                if msg.get("text") is not None:
                    if len(msg["text"])>32*1024**2:
                        raise ValueError("素材过大")
                    command=json.loads(msg["text"])
                    if not isinstance(command,dict):
                        raise ValueError("不支持的会话操作")
                    action=command.get("type")
                    if action=="stop":
                        break
                    if action=="ping":
                        await ws.send_json({"type":"pong"})
                        continue
                    if action not in ("start","update") or ready!=(action=="update"):
                        raise ValueError("不支持的会话操作")
                    try:
                        prepared=await asyncio.to_thread(prepare_settings,runtime,command,not ready)
                    except ValueError as exc:
                        if not ready:
                            raise
                        if stop.is_set():
                            break
                        await ws.send_json({"type":"rejected","detail":safe_message(exc)})
                        continue
                    if stop.is_set():
                        break
                    await ws.send_json({"type":"loading"})
                    size=await asyncio.to_thread(apply_inputs,runtime,command,not ready,prepared=prepared)
                    if stop.is_set():
                        break
                    ready=True
                    if runtime.job.task=="editing":
                        first=True
                    await ws.send_json({"type":"ready","first":first,**(size or {})})
                elif ready:
                    data=msg["bytes"]
                    if len(data)>32*1024**2:
                        raise ValueError("输入过大")
                    frames=await asyncio.to_thread(generate,runtime,data,first)
                    if stop.is_set():
                        break
                    first=False
                    await ws.send_json(dict(type="result",count=len(frames)))
                    for frame in frames:
                        if stop.is_set():
                            break
                        await ws.send_bytes(frame)
                else:
                    raise ValueError("请先设置首帧和提示词")
        except (WebSocketDisconnect,ConnectionError):
            pass
        except Exception as exc:
            if not stop.is_set():
                with suppress(Exception):
                    await ws.send_json(dict(type="error",detail=safe_message(exc)))
        finally:
            stopped.cancel()
            with suppress(asyncio.CancelledError):
                await stopped
            if reader is not None:
                reader.cancel()
                try:
                    await reader
                except (asyncio.CancelledError,WebSocketDisconnect,ConnectionError):
                    pass
                except Exception as exc:
                    with suppress(Exception):
                        await ws.send_json(dict(type="error",detail=safe_message(exc)))
            try:
                if runtime is not None:
                    runtime.cancel.set()
                    await asyncio.shield(asyncio.to_thread(runtime.close))
            finally:
                self.manual_runtime=None
                self.manual_stop=None
                self.busy=False
            try:
                await ws.close()
            except Exception:
                pass

    async def __call__(self,scope,receive,send):
        prefix=scope.get("root_path","").rstrip("/")
        path=scope["path"].removeprefix(prefix) or "/"
        websocket=scope["type"]=="websocket"
        self.last_seen=time.monotonic()
        def respond(x,code=200):
            return JSONResponse(x,status_code=code,headers={"Cache-Control":"no-store"})(scope,receive,send)
        if self.closed:
            if websocket:
                return await send({"type":"websocket.close","code":1008})
            return await respond({"detail":"会话已过期，请重新执行节点"},410)
        if websocket:
            headers=dict(scope["headers"])
            host=headers.get(b"host",b"").decode()
            if headers.get(b"origin",b"").decode() not in ("http://"+host,"https://"+host):
                return await send({"type":"websocket.close","code":1008})
            if path=="/local":
                return await self.local(WebSocket(scope,receive,send))
        if path=="/" and not websocket:
            query=parse_qs(scope.get("query_string",b"").decode())
            name=query.get("model",[None])[0]
            if self.allow_model and not self.busy and not self.sockets and not self.network and name in weights.MODELS:
                options={"model":name}
                choices={"resolution":PRESETS,"precision":("quantized","bf16","int6","int4"),
                         "placement":("auto","resident","stream","compat"),"attention":("auto","sdpa","official","cudnn","sage_triton"),
                         "text_device":("auto","cpu","cuda")}
                for key,allowed in choices.items():
                    if key in query and query[key][0] in allowed:
                        options[key]=query[key][0]
                for key,limit in (("gpu",64),("seed",2**63)):
                    value=query.get(key,[""])[0]
                    if re.fullmatch("[0-9]{1,19}",value) and int(value)<limit:
                        options[key]=int(value)
                if name.endswith("-pro") and options.get("precision",self.job.precision) in ("int6","int4"):
                    options["precision"]="quantized"
                self.job=replace(self.job,**options)
            html=(BASE/"panel/index.html").read_text(encoding="utf8")
            return await HTMLResponse(html,headers={"Cache-Control":"no-store","Referrer-Policy":"no-referrer"})(scope,receive,send)
        if path=="/status" and not websocket:
            root=self.root_provider() if self.root_provider else self.job.root
            return await respond(dict(model=self.job.model,task=self.job.task,busy=self.busy or bool(self.sockets),
                generation=self.generation if self.busy else None,
                director=bool(os.getenv("DASHSCOPE_API_KEY")),network=self.network,
                ready=weights.scan(root,self.job.model,self.job.precision)["ready"],resolution=self.job.resolution,
                precision=self.job.precision,placement=self.job.placement,seed=self.job.seed,gpu=self.job.gpu,
                text_device=self.job.text_device,attention=self.job.attention))
        if path in ("/enable","/disable","/stop") and not websocket:
            if scope["method"]!="POST" or dict(scope["headers"]).get(b"x-vidu-action")!=b"confirm":
                return await respond({"detail":"请显式确认操作"},403)
            if path=="/stop":
                requested=parse_qs(scope.get("query_string",b"").decode()).get("generation")
                if requested is not None and (not self.busy or requested!=[str(self.generation)]):
                    return await respond({"ok":True})
                self.stop_manual()
                if self.server:
                    self.server.supervisor.cancel.set()
                if self.network:
                    await self.end_network()
                return await respond({"ok":True})
            if self.busy or self.sockets:
                return await respond({"detail":"请先结束会话"},409)
            if path=="/disable":
                await self.end_network()
                return await respond({"ok":True})
            if not os.getenv("DASHSCOPE_API_KEY"):
                return await respond({"detail":"请在本机环境配置 DASHSCOPE_API_KEY，并重新启动宿主"},409)
            self.network=True
            return await respond({"ok":True})
        if not self.network:
            if websocket:
                return await send({"type":"websocket.close","code":1008})
            return await respond({"detail":"联网导演未启用"},403)
        token=transport.current.set(self)
        try:
            director=await self.director_app()
            if director is None:
                if websocket:
                    return await send({"type":"websocket.close","code":1008})
                return await respond({"detail":"联网导演未启用"},403)
            if websocket:
                self.sockets+=1
            try:
                if path=="/video/media" and websocket and self.job.task=="avatar":
                    return await (await self.engine()).media(WebSocket(scope,receive,send))
                if path.startswith(("/live.flv","/flv/","/stream/","/moderation/")):
                    engine=await self.engine()
                    return await engine.app(scope,receive,send)
                if path=="/studio" or path.startswith("/static/"):
                    from .director.service import serve
                    if path=="/studio":
                        text=serve.studio_file("index.html")
                        mime="text/html"
                    elif path[8:] in serve._STATIC_SCRIPTS:
                        text=serve.studio_file(serve._STATIC_SCRIPTS[path[8:]])
                        mime="text/javascript"
                    else:
                        return await respond({},404)
                    text=text.replace('"/static/','"'+prefix+'/static/').replace('"/api/','"'+prefix+'/api/')
                    text=text.replace('"'+'/config"','"'+prefix+'/config"').replace(chr(96)+'/api/',chr(96)+prefix+'/api/')
                    text=text.replace('"/ws/editing"','"'+prefix+'/ws/editing"').replace(chr(36)+'{location.host}/ws',chr(36)+'{location.host}'+prefix+'/ws')
                    text=text.replace('const url = new URL(mediaUrl(info.url));','const url = new URL(mediaUrl("'+prefix+'/video/media"));')
                    text=text.replace('fetch(reference.url)','fetch(reference.url.startsWith("/") ? "'+prefix+'" + reference.url : reference.url)')
                    return await Response(text,media_type=mime,headers={"Referrer-Policy":"no-referrer"})(scope,receive,send)
                return await director(scope,receive,send)
            finally:
                if websocket:
                    self.sockets-=1
        finally:
            transport.current.reset(token)
