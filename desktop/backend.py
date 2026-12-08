"""Private loopback UI for the portable application. Only this application owns its worker."""
from __future__ import annotations
import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import gc
import hmac
import importlib.util
import io
import json
import logging
import math
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request as HttpRequest, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from filelock import FileLock, Timeout
from pydantic import BaseModel, ConfigDict, Field

HERE = Path(__file__).resolve().parent
ROOT = Path(os.getenv("VIDU_HOME", str(HERE.parent))).resolve()
if (HERE / "vidus3").is_dir():
    sys.path.insert(0,str(HERE))
else:
    sys.path.insert(0,str(HERE.parent / "ComfyUI-ViduS3-T8"))
from vidus3 import weights, __version__
from vidus3.engine.timeline import AvatarReferenceChange
from vidus3.request import Request, example, ASSETS, output_size
from vidus3.inference import run, GPU_LOCK
from vidus3.live import LiveHub

TOKEN = os.environ.pop("VIDU_SESSION_TOKEN", None) or secrets.token_urlsafe(32)
SETTINGS = ROOT / "settings.json"
LOCK = threading.RLock()
CHANGED = threading.Condition(LOCK)
SHUTDOWN = threading.Event()
JOBS = []
PREVIEWS: dict[str, bytes] = {}
CURRENT = None
CANCEL = threading.Event()
PAUSED = False
DL_STOP = threading.Event()
DOWNLOAD = {"status": "idle", "files": {}}
DOWNLOAD_THREAD = None
LOG = logging.getLogger("vidu.desktop")
DIAG = {}
UPLOADS = 0
LIVE_ADMISSIONS = 0
STARTUP_NOTICES = []
DATA_LEASE = None
DIRECTORIES = ("models","outputs","userdata","temp","logs")


class InvalidLocalData(ValueError):
    pass


class UserDataInUse(OSError):
    pass


def save_json(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name("." + path.name + ".tmp")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return default
    except (UnicodeError, json.JSONDecodeError) as e:
        raise InvalidLocalData(f"{path.name} 内容损坏或不是有效的 JSON") from e


def config():
    cfg = read_json(SETTINGS,{})
    if not isinstance(cfg,dict) or any(cfg.get(k) is not None and not isinstance(cfg[k],str) for k in DIRECTORIES):
        raise InvalidLocalData("settings.json 中的目录配置无效")
    return {k:Path(cfg.get(k) or ROOT / k).expanduser().resolve() for k in DIRECTORIES}


def db():
    return config()["userdata"] / "jobs.json"


def persist():
    save_json(db(),dict(paused=PAUSED,jobs=JOBS))


def apply_report(job, report):
    video=next(s for s in report["media"]["streams"] if s["codec_type"]=="video")
    width,height,frames=map(int,(video["width"],video["height"],video["nb_read_frames"]))
    seconds=float(report["seconds"])
    if min(width,height,frames)<1 or not math.isfinite(seconds) or seconds<0:
        raise ValueError("成片报告的尺寸、帧数或耗时无效")
    job["description"]={**job["description"],"width":width,"height":height,"frames":frames,"estimated":False}
    job.update(status="done",stage="done",progress=100,seconds=seconds,error="")


def recover_result(job):
    output=Path(job["output"])
    try:
        if output.suffix.lower()!=".mp4" or not weights.file_size(output):
            return False
        report=read_json(output.with_suffix(".json"),{})
        if report.get("status")!="passed" or report.get("model")!=job["payload"]["model"]:
            return False
        apply_report(job,report)
        return True
    except (AttributeError, KeyError, OSError, StopIteration, TypeError, ValueError):
        return False


def load_history(path):
    state=read_json(path,{})
    if not isinstance(state,dict) or not isinstance(state.get("jobs",[]),list):
        raise InvalidLocalData("任务历史格式无效")
    rows=state.get("jobs",[])
    ids=set()
    interrupted=False
    for job in rows:
        if (not isinstance(job,dict) or not isinstance(job.get("id"),str) or job["id"] in ids
            or not isinstance(job.get("output"),str) or not isinstance(job.get("payload"),dict)
            or job["payload"].get("model") not in weights.MODELS
            or not isinstance(job.get("description"),dict) or not isinstance(job.get("status"),str)):
            raise InvalidLocalData("任务历史包含无效记录")
        ids.add(job["id"])
        job.pop("frame",None)
        if job["status"] in ("running","stopping"):
            if not recover_result(job):
                job.update(status="interrupted",error="上次运行意外中断，可重新执行",stage="interrupted")
                interrupted=True
    paused=bool(state.get("paused",False)) or interrupted and any(j["status"]=="queued" for j in rows)
    return paused,rows


def install_history(history):
    global JOBS,PAUSED
    PAUSED,JOBS=history
    PREVIEWS.clear()


def open_db():
    path=db()
    install_history(load_history(path))


def preserve_corrupt_file(path):
    backup=path.with_name(f"{path.stem}.corrupt-{uuid4().hex[:8]}{path.suffix}")
    path.rename(backup)
    STARTUP_NOTICES.append({"file":path.name,"backup":backup.name})


def apply_temp(directory):
    directory.mkdir(exist_ok=True,parents=True)
    for key in ("TMP","TEMP","TMPDIR"):
        os.environ[key]=str(directory)
    tempfile.tempdir=str(directory)


def reserve_userdata(directory):
    directory.mkdir(exist_ok=True,parents=True)
    # Settings handlers can transfer an active lease from a worker thread.
    lease=FileLock(directory/"jobs.json.lock",timeout=0,thread_local=False)
    try:
        lease.acquire()
    except Timeout as e:
        raise UserDataInUse("该用户数据目录正被另一个 Vidu S3 实例使用，请关闭那个实例或选择其他目录。") from e
    return lease


def set_userdata_lease(lease):
    global DATA_LEASE
    old,DATA_LEASE=DATA_LEASE,lease
    if old is not None:
        old.release()


def open_workspace():
    STARTUP_NOTICES.clear()
    try:
        paths=config()
    except InvalidLocalData:
        preserve_corrupt_file(SETTINGS)
        paths=config()
    lease=reserve_userdata(paths["userdata"])
    try:
        try:
            open_db()
        except InvalidLocalData:
            preserve_corrupt_file(db())
            open_db()
        apply_temp(paths["temp"])
    except BaseException:
        lease.release()
        raise
    set_userdata_lease(lease)


def system_info():
    try:
        r=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version,compute_cap",
                          "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=9,
                         creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),check=True)
        gpus=[]
        for line in r.stdout.strip().splitlines():
            name,total,free,driver,cap=[s.strip() for s in line.split(",")]
            gpus.append(dict(name=name,total=int(total),free=int(free),driver=driver,cap=cap))
    except Exception:
        gpus=[]
    modules=["torch","triton","transformers","av","imageio_ffmpeg","soundfile","safetensors","einops"]
    return dict(gpus=gpus,python=sys.version.split()[0],missing=[m for m in modules if not importlib.util.find_spec(m)],
                version=__version__,director=bool(os.getenv("DASHSCOPE_API_KEY")),updated=time.time())


def refresh():
    DIAG.update(system_info())


def log_handler(logdir):
    logdir.mkdir(exist_ok=True,parents=True)
    handler=RotatingFileHandler(logdir/"application.log",maxBytes=2000000,backupCount=3,encoding="utf8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    return handler


def setup_logs(handler):
    for h in LOG.handlers[:]:
        LOG.removeHandler(h)
        h.close()
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)


class Record(BaseModel):
    model_config=ConfigDict(extra="forbid")


class Event(Record):
    start: float = Field(ge=0,allow_inf_nan=False)
    images: list[str] = Field(default_factory=list,max_length=3)


class Creation(Record):
    model: str
    prompt: str = Field(max_length=1_000_000)
    image: str | None = None
    audio: str | None = None
    video: str | None = None
    references: list[str] = Field(default_factory=list,max_length=2)
    events: list[Event] = Field(default_factory=list,max_length=1000)
    duration: float | None = Field(default=None,gt=0,le=86400,allow_inf_nan=False)
    resolution: str = "384"
    seed: int = Field(default=42,ge=0,le=2**53-1)
    placement: str = "auto"
    attention: str = "auto"
    text_device: str = "auto"
    precision: str = "quantized"
    gpu: int = Field(default=0,ge=0,le=63)
    multi: bool = False
    keep_audio: bool = False
    debug: bool = False
    name: str = Field(default="",max_length=120)


class Download(Record):
    models: list[str] = Field(min_length=1,max_length=4)
    precision: str = "quantized"
    verify: bool = False


def resolve_media(name):
    if not name:
        return None
    if name.startswith("sample-"):
        candidate=ASSETS / name[7:]
        if name[7:] not in {p.name for p in ASSETS.glob("*_example_*") if p.suffix in INPUTS}:
            raise ValueError("未知示例")
    else:
        if not re.fullmatch(r"[0-9a-f]{32}\.[a-z0-9]{2,5}",name):
            raise ValueError("无效素材编号")
        candidate=config()["userdata"] / "media" / name
    if not candidate.is_file():
        raise FileNotFoundError("素材不存在，请重新选择")
    return candidate


def make_request(payload,dest):
    values=payload.model_dump(exclude={"name","image","audio","video","references","events"})
    return Request(**values,root=config()["models"],output=dest,
                  image=resolve_media(payload.image),audio=resolve_media(payload.audio),video=resolve_media(payload.video),
                  references=tuple(map(resolve_media,payload.references)),
                  events=tuple(AvatarReferenceChange(e.start,tuple(map(resolve_media,e.images))) for e in payload.events))


def describe(payload):
    import av
    import soundfile as sf
    from PIL import Image
    try:
        task,segments=make_request(payload,config()["temp"]/(uuid4().hex+".mp4")).validate()
    except sf.SoundFileError as e:
        raise ValueError("无法读取驱动音频，请换用有效的 WAV、MP3 或 FLAC 文件") from e
    if task.task=="avatar":
        with Image.open(task.image) as im:
            w,h=im.size
        frames=round(task.duration*24)+1
    else:
        try:
            with av.open(str(task.video)) as f:
                if not f.streams.video:
                    raise ValueError("找不到视频轨")
                stream=f.streams.video[0]
                w,h=stream.width,stream.height
                seconds=float(stream.duration*stream.time_base) if stream.duration else (f.duration or 0)/av.time_base
                if not seconds:
                    if next(f.decode(stream),None) is None:
                        raise ValueError("源视频没有可读取的画面")
                    seconds=task.duration
                frames=max(1,round(min(task.duration or seconds,seconds)*24)) if seconds else None
        except av.error.FFmpegError as e:
            raise ValueError("无法读取源视频，请换用有效的视频文件") from e
    width,height=output_size(task.task,w,h,task.resolution)
    return dict(width=width,height=height,frames=frames,fps=24,segments=len(segments),
                events=[dict(start=e.start,at=math.ceil(e.start*2)/2,count=len(e.images)) for e in task.events],
                estimated=task.task=="editing",warning="长提示可能被截断，请检查 4096 token 限制" if any(len(s.prompt)>4096 for s in segments) else "")


def find_job(job_id):
    for job in JOBS:
        if job["id"]==job_id:
            return job
    raise HTTPException(404,"找不到任务")


def add_job(payload):
    with CHANGED:
        desc=describe(payload)
        uid=uuid4().hex
        label=payload.name.strip() or ("数字人" if payload.model.startswith("avatar") else "视频编辑")
        stamp=datetime.now().strftime("%Y%m%d-%H%M%S")
        dest=config()["outputs"] / f"{payload.model}-{stamp}-{uid[:8]}.mp4"
        item=dict(id=uid,name=label,status="queued",created=time.time(),stage="queued",progress=0,
                  payload=payload.model_dump(),output=str(dest),description=desc,favorite=False,error="")
        JOBS.append(item)
        try:
            persist()
        except OSError:
            JOBS.pop()
            raise
        CHANGED.notify_all()
    return uid


def public_job(job):
    return {**{k:v for k,v in job.items() if k not in ("output","payload")},
            "model":job["payload"]["model"],"available":job["status"]=="done" and Path(job["output"]).is_file()}


RANGES={"preflight":(0,3),"prepare_inputs":(3,17),"text":(4,16),"encode_pixels":(17,25),
        "backbone":(25,65),"refiner_decode_feedback":(65,95),"save":(95,100)}


def worker():
    global CURRENT
    while not SHUTDOWN.is_set():
        with CHANGED:
            if SHUTDOWN.is_set():
                break
            job=next((j for j in JOBS if j["status"]=="queued"),None)
            if PAUSED or not job or DOWNLOAD["status"]=="running":
                CHANGED.wait(timeout=1)
                continue
            CANCEL.clear()
            CURRENT=job["id"]
            job.update(status="running",started=time.time(),stage="preflight")
            try:
                persist()
            except OSError as e:
                job.update(status="failed",stage="failed",error=safe_error(e))
                CURRENT=None
                LOG.error("Could not persist job %s: %s",job["id"],safe_error(e))
                continue
        def check():
            if CANCEL.is_set() or SHUTDOWN.is_set():
                raise InterruptedError("已取消生成")
        def progress(stage,index,total):
            check()
            with LOCK:
                if stage=="retry_stream":
                    PREVIEWS.pop(job["id"],None)
                    job.update(stage=stage,step=0,steps=1,progress=0,frame=0,retry_stream=True)
                elif stage=="placement":
                    job.update(resident=index,layers=total)
                elif stage=="quantize" or stage in RANGES:
                    a,b=RANGES.get(stage,(25,34))
                    if stage=="backbone" and job["payload"].get("precision") in ("int6","int4") and total>1:
                        a=34
                    job.update(stage=stage,step=index,steps=total,progress=round(a+(b-a)*index/max(total,1),1))
        def preview(arr,n,total):
            from PIL import Image
            frame=Image.fromarray(arr)
            frame.thumbnail((640,640))
            # FileResponse keeps an open handle while the browser reads a frame.
            # An immutable snapshot avoids replace-on-open failures on Windows.
            buf=io.BytesIO()
            frame.save(buf,"JPEG",quality=80)
            with LOCK:
                PREVIEWS[job["id"]]=buf.getvalue()
                job["frame"]=n
        try:
            task=make_request(Creation(**job["payload"]),Path(job["output"]))
            report=run(task,check=check,progress=progress,preview=preview)
            with LOCK:
                apply_report(job,report)
            LOG.info("Completed %s",job["id"])
        except InterruptedError:
            with LOCK:
                job.update(status="cancelled",stage="cancelled")
        except Exception as e:
            LOG.error("Job %s failed (%s) %s",job["id"],type(e).__name__,safe_error(e))
            with LOCK:
                job.update(status="failed",stage="failed",error=safe_error(e))
        finally:
            with CHANGED:
                PREVIEWS.pop(job["id"],None)
                job.pop("frame",None)
                job["finished"]=time.time()
                CURRENT=None
                try:
                    persist()
                except OSError as e:
                    LOG.error("Could not persist job %s: %s",job["id"],safe_error(e))
                finally:
                    CHANGED.notify_all()


def safe_error(e):
    message=str(e)
    if "out of memory" in message.lower():
        return "显存不足。请选择逐层卸载、将文本编码放在 CPU，并降低分辨率后重试。"
    message=re.sub(r"https?://[^\s]+|(?:hf_|sk-)[\w.-]+","[已隐藏]",message)
    return (message or type(e).__name__)[:720]


def do_download(data,root):
    global DOWNLOAD
    def notify(e):
        with LOCK:
            DOWNLOAD["files"][e["path"]]=e
            DOWNLOAD["latest"]=e["path"]
    try:
        weights.download(root,data.models,precision=data.precision,verify=data.verify,notify=notify,stop=DL_STOP)
        status,error="done",""
    except InterruptedError:
        status,error="paused",""
    except Exception as exc:
        status,error="failed",safe_error(exc)
    with CHANGED:
        DOWNLOAD.update(status=status,error=error,finished=time.time())
        CHANGED.notify_all()


def signal_shutdown():
    SHUTDOWN.set()
    CANCEL.set()
    DL_STOP.set()


def pause_pending_jobs():
    global PAUSED
    with CHANGED:
        if not PAUSED and any(j["status"]=="queued" for j in JOBS):
            PAUSED=True
            try:
                persist()
            except OSError as e:
                LOG.error("Could not save paused queue: %s",safe_error(e))
        CHANGED.notify_all()


def stop_realtime():
    hub.stop_manual()
    if hub.server:
        hub.server.supervisor.cancel.set()


@asynccontextmanager
async def lifespan(app):
    SHUTDOWN.clear()
    runner=None
    try:
        try:
            open_workspace()
        except UserDataInUse as e:
            print(f"VIDU_START_ERROR={e}",flush=True)
            raise
        setup_logs(log_handler(config()["logs"]))
        threading.Thread(target=refresh,daemon=True).start()
        runner=threading.Thread(target=worker,daemon=True,name="S3 generation queue")
        runner.start()
        yield
    finally:
        if runner is not None:
            signal_shutdown()
            stop_realtime()
            await asyncio.to_thread(pause_pending_jobs)
        try:
            if runner is not None:
                await hub.close()
        finally:
            threads=[thread for thread in (runner,DOWNLOAD_THREAD) if thread is not None]
            await asyncio.gather(*(asyncio.to_thread(thread.join,2) for thread in threads))
            # Keep the lease until process exit if a job is still unwinding.
            if runner is None or not runner.is_alive():
                set_userdata_lease(None)
            for handler in LOG.handlers[:]:
                LOG.removeHandler(handler)
                handler.close()


app=FastAPI(lifespan=lifespan,docs_url=None,redoc_url=None,openapi_url=None)
MEDIA_EXTENSIONS={
    "image":{".png",".jpg",".jpeg",".webp"},
    "audio":{".wav",".mp3",".flac",".ogg",".m4a",".aac",".opus"},
    "video":{".mp4",".mov",".avi",".webm",".mkv",".m4v"},
}
INPUTS=set().union(*MEDIA_EXTENSIONS.values())
app.mount("/ui",StaticFiles(directory=HERE/"ui"),name="ui")
hub=LiveHub(Request("avatar-mini",ROOT/"models",ROOT/"outputs/live.mp4","",resolution="384"),
            root_provider=lambda:config()["models"])


async def live_panel(scope,receive,send):
    global LIVE_ADMISSIONS
    websocket=scope["type"]=="websocket"
    if websocket:
        from starlette.requests import HTTPConnection
        request=HTTPConnection(scope)
        if not hmac.compare_digest(request.cookies.get("vidu_session","").encode(),TOKEN.encode()):
            return await send({"type":"websocket.close","code":1008})
    starts_session=websocket or scope.get("method")=="POST" and scope["path"].endswith("/enable")
    if not starts_session:
        return await hub(scope,receive,send)
    with LOCK:
        downloading=DOWNLOAD["status"]=="running"
        if not downloading:
            LIVE_ADMISSIONS+=1
    if downloading:
        detail="请先暂停或完成权重下载，再开始实时互动"
        if websocket:
            from starlette.websockets import WebSocket
            connection=WebSocket(scope,receive,send)
            await connection.accept()
            await connection.send_json({"type":"error","detail":detail})
            return await connection.close(code=1013)
        return await JSONResponse({"detail":detail},409)(scope,receive,send)
    try:
        await hub(scope,receive,send)
    finally:
        with LOCK:
            LIVE_ADMISSIONS-=1


app.mount("/live",live_panel)


@app.middleware("http")
async def security(request,call_next):
    host=request.headers.get("host","")
    if not re.fullmatch(r"(127\.0\.0\.1|localhost)(:\d+)?",host):
        return JSONResponse({"detail":"非法主机"},403)
    origin=request.headers.get("origin")
    if origin and origin!=f"http://{host}":
        return JSONResponse({"detail":"非法来源"},403)
    if request.url.path!="/open" and not hmac.compare_digest(request.cookies.get("vidu_session","").encode(),TOKEN.encode()):
        return JSONResponse({"detail":"请从桌面启动器重新打开工作区"},401)
    try:
        response=await call_next(request)
    except (ValueError,FileNotFoundError,PermissionError,OSError) as e:
        return JSONResponse({"detail":safe_error(e)},400)
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["Cache-Control"]="no-store"
    response.headers["X-Frame-Options"]="SAMEORIGIN"
    return response


@app.get("/open")
def enter(key:str):
    if not hmac.compare_digest(key.encode(),TOKEN.encode()):
        raise HTTPException(401,"启动凭据已过期")
    res=RedirectResponse("/",303)
    res.set_cookie("vidu_session",TOKEN,httponly=True,samesite="strict")
    return res


@app.get("/")
def index():
    return FileResponse(HERE/"ui/index.html")


@app.get("/api/state")
def state():
    with LOCK:
        transfer=DOWNLOAD.copy()
        files=transfer.pop("files",{}).copy()
        transfer["received"]=sum(x.get("bytes",0) for x in files.values())
        transfer["count"]=sum(x["stage"] in ("done","cached") for x in files.values())
        transfer["active"]=[x for x in files.values() if x["stage"] not in ("done","cached")][-8:]
        transfer["recent"]=files.get(transfer.get("latest"))
        return dict(jobs=[public_job(j) for j in reversed(JOBS)],paused=PAUSED,current=CURRENT,
                    system=DIAG.copy(),download=transfer,notices=STARTUP_NOTICES.copy())


@app.get("/api/activity")
def activity():
    with LOCK:
        return {"active":bool(CURRENT or UPLOADS or LIVE_ADMISSIONS or hub.busy or hub.sockets or hub.network
                             or DOWNLOAD["status"]=="running" or any(j["status"]=="queued" for j in JOBS))}


@app.get("/api/license")
def license_text():
    folder=Path(weights.__file__).parent.parent
    files=[folder / name for name in ("LICENSE","NOTICE","THIRD_PARTY_NOTICES.md")]
    return {"content":"\n\n".join(p.read_text(encoding="utf8") for p in files if p.is_file())}


@app.post("/api/plan")
def plan(data:Download):
    root=config()["models"]
    drive=root
    while not drive.exists() and drive!=drive.parent:
        drive=drive.parent
    files={f["path"]:f for m in data.models for f in weights.files_for(m,data.precision)}
    needed=0
    for name,item in files.items():
        p=root/name
        if weights.file_size(p)!=item["size"]:
            needed+=item["size"]-weights.partial_size(p.with_name(p.name+".part"),item["size"])
    return dict(needed=needed,free=shutil.disk_usage(drive).free,count=len(files))


@app.get("/api/system")
def system(precision:str="quantized"):
    return system_snapshot(config(),precision)


def system_snapshot(cfg,precision="quantized"):
    if precision in ("int4","int6"):
        precision="quantized"
    drive=cfg["models"]
    while not drive.exists() and drive!=drive.parent:
        drive=drive.parent
    return dict(paths={k:str(v) for k,v in cfg.items()},free=shutil.disk_usage(drive).free,
                system=DIAG.copy(),models=[weights.scan(cfg["models"],m,precision) for m in weights.MODELS])


@app.post("/api/refresh")
def diagnostics():
    refresh()
    return DIAG


@app.post("/api/settings")
def settings(values:dict[str,str]):
    with CHANGED:
        if UPLOADS:
            raise HTTPException(409,"请等待素材上传结束")
        if CURRENT or LIVE_ADMISSIONS or hub.busy or hub.sockets or hub.network or DOWNLOAD["status"]=="running" or any(j["status"]=="queued" for j in JOBS):
            raise HTTPException(409,"请先完成或取消队列中的任务与下载")
        original=config()
        cfg=original.copy()
        for key,value in values.items():
            if key not in cfg or not Path(value).is_absolute():
                raise ValueError("请选择有效的本机目录")
            cfg[key]=Path(value).resolve()
        for key in values:
            cfg[key].mkdir(exist_ok=True,parents=True)
        lease=handler=None
        try:
            if cfg["userdata"]!=original["userdata"]:
                lease=reserve_userdata(cfg["userdata"])
                history=load_history(cfg["userdata"]/"jobs.json")
            snapshot=system_snapshot(cfg)
            if cfg["logs"]!=original["logs"]:
                handler=log_handler(cfg["logs"])
            save_json(SETTINGS,{k:str(v) for k,v in cfg.items()})
        except UserDataInUse as e:
            raise HTTPException(409,str(e)) from e
        except BaseException:
            if lease is not None:
                lease.release()
            if handler is not None:
                handler.close()
            raise
        if lease is not None:
            install_history(history)
            set_userdata_lease(lease)
        if handler is not None:
            setup_logs(handler)
        if cfg["temp"]!=original["temp"]:
            apply_temp(cfg["temp"])
        return snapshot


@app.post("/api/download")
def download(data:Download):
    global DOWNLOAD,DOWNLOAD_THREAD
    with LOCK:
        if DOWNLOAD["status"]=="running":
            raise HTTPException(409,"已有下载任务")
        if CURRENT or LIVE_ADMISSIONS or hub.busy or hub.sockets or hub.network:
            raise HTTPException(409,"请在当前生成或实时会话结束后更新权重")
        root=config()["models"]
        files={f["path"]:f for m in data.models for f in weights.files_for(m,data.precision)}
        total=sum(f["size"] for f in files.values())
        DL_STOP.clear()
        DOWNLOAD=dict(status="running",files={},started=time.time(),total=total,filecount=len(files),models=data.models)
        DOWNLOAD_THREAD=threading.Thread(target=do_download,args=(data,root),daemon=True,name="S3 model download")
        DOWNLOAD_THREAD.start()
    return {"ok":True}


@app.post("/api/download/pause")
def pause_download():
    with LOCK:
        if DOWNLOAD["status"]=="running":
            DL_STOP.set()
    return {"ok":True}


@app.post("/api/media")
def upload(file:UploadFile=File(...),kind:str|None=Form(None)):
    global UPLOADS
    ext=Path(file.filename or "").suffix.lower()
    if ext not in INPUTS:
        raise ValueError("不支持此素材格式")
    if kind is not None and ext not in MEDIA_EXTENSIONS.get(kind,set()):
        raise ValueError("素材格式与所选位置不匹配")
    with LOCK:
        directory=config()["userdata"]/"media"
        UPLOADS+=1
    try:
        return save_media(directory,file,ext)
    finally:
        with LOCK:
            UPLOADS-=1


def save_media(directory,file,ext):
    directory.mkdir(exist_ok=True,parents=True)
    path=directory/(uuid4().hex+ext)
    converted=None
    def check():
        if SHUTDOWN.is_set():
            raise InterruptedError("程序正在关闭，已停止保存素材")
    try:
        check()
        with path.open("xb") as out:
            while chunk:=file.file.read(4<<20):
                check()
                out.write(chunk)
        if ext in MEDIA_EXTENSIONS["image"]:
            from PIL import Image
            try:
                with Image.open(path) as img:
                    img.verify()
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as e:
                raise ValueError("无法读取图片，请换用有效的 PNG、JPEG 或 WebP 文件") from e
        if ext in {".m4a",".aac",".opus"}:
            from vidus3.media import run_ffmpeg
            converted=path.with_suffix(".wav")
            try:
                run_ffmpeg("-i",path,"-vn","-ar","48000","-ac","2",converted,check=check)
            except RuntimeError as e:
                raise ValueError("无法转换该音频，请换用有效的 WAV、MP3 或 FLAC 文件") from e
            path.unlink()
            path=converted
        check()
        return dict(id=path.name,name=file.filename)
    except BaseException:
        path.unlink(missing_ok=True)
        if converted is not None:
            converted.unlink(missing_ok=True)
        raise


@app.get("/api/media/{name}")
def media(name:str):
    return FileResponse(resolve_media(name))


@app.get("/api/example/{model}")
def load_example(model:str):
    if model not in weights.MODELS:
        raise ValueError("不支持的模型")
    job=example(model,config()["models"],Path("example.mp4"),duration=3)
    def tag(p):
        return "sample-"+p.name if p else None
    return dict(image=tag(job.image),audio=tag(job.audio),video=tag(job.video),prompt=job.prompt,
                references=[tag(p) for p in job.references],events=[],duration=job.duration,model=model)


@app.post("/api/preflight")
def preflight(payload:Creation):
    return describe(payload)


@app.post("/api/jobs")
def enqueue(payload:Creation):
    return {"id":add_job(payload)}


@app.post("/api/queue/{mode}")
def queue(mode:str):
    global PAUSED
    with CHANGED:
        if mode not in ("pause","resume"):
            raise ValueError("无效的队列操作")
        paused=mode=="pause"
        save_json(db(),dict(paused=paused,jobs=JOBS))
        PAUSED=paused
        CHANGED.notify_all()
    return {"paused":PAUSED}


@app.get("/api/jobs/{job_id}")
def job_detail(job_id:str):
    with LOCK:
        return find_job(job_id).copy()


@app.post("/api/jobs/{job_id}/{action}")
def act(job_id:str,action:str):
    with CHANGED:
        job=find_job(job_id)
        previous=job.copy()
        stop_current=False
        if action=="cancel":
            if job["status"]=="queued":
                job.update(status="cancelled",stage="cancelled",finished=time.time())
            elif CURRENT==job_id and job["status"]=="running":
                stop_current=True
                job.update(status="stopping",stage="stopping")
            else:
                return public_job(job)
        elif action=="favorite":
            job["favorite"]=not job["favorite"]
        elif action=="retry":
            return {"id":add_job(Creation(**job["payload"]))}
        else:
            raise HTTPException(400,"未知操作")
        try:
            persist()
        except OSError:
            job.clear()
            job.update(previous)
            raise
        if stop_current:
            CANCEL.set()
        CHANGED.notify_all()
        return public_job(job)


@app.get("/api/result/{job_id}/{kind}")
def result(job_id:str,kind:str):
    job=find_job(job_id)
    if kind=="preview":
        with LOCK:
            data=PREVIEWS.get(job_id)
        if data is None:
            raise HTTPException(404,"当前没有预览")
        return Response(data,media_type="image/jpeg",headers={"Cache-Control":"no-store"})
    elif kind in ("video","report") and job["status"]=="done":
        path=Path(job["output"])
        if kind=="report":
            path=path.with_suffix(".json")
    else:
        raise HTTPException(404,"结果未就绪")
    if not path.is_file():
        raise HTTPException(404,"文件已移动或删除")
    return FileResponse(path,filename=path.name if kind=="report" else None)


@app.post("/api/release")
def release():
    if not GPU_LOCK.acquire(blocking=False):
        raise HTTPException(409,"请先结束当前任务")
    try:
        gc.collect()
        if "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()
        return {"ok":True}
    finally:
        GPU_LOCK.release()


def main():
    import uvicorn
    # Load native array libraries on the main thread before any worker can use them.
    import numpy
    import av
    import soundfile
    sock=socket.socket()
    sock.bind(("127.0.0.1",0))
    print("VIDU_PORT="+str(sock.getsockname()[1]),flush=True)
    server=uvicorn.Server(uvicorn.Config(app,log_level="warning",access_log=False,ws_max_size=32*1024**2))
    async def serve():
        loop=asyncio.get_running_loop()
        def watch():
            if os.name=="nt":
                # A blocking CRT stdin read can hold a Windows runtime lock needed
                # by DLL imports. Only read once the Electron pipe has bytes.
                import ctypes
                import msvcrt
                handle=ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
                count=ctypes.c_uint32()
                while not SHUTDOWN.wait(.2):
                    if not ctypes.windll.kernel32.PeekNamedPipe(handle,None,0,None,ctypes.byref(count),None):
                        break
                    if count.value and b"quit" in os.read(sys.stdin.fileno(),count.value):
                        break
            else:
                for line in sys.stdin:
                    if line.strip()=="quit":
                        break
            signal_shutdown()
            loop.call_soon_threadsafe(stop_realtime)
            server.should_exit=True
        if os.environ.get("VIDU_DESKTOP")=="1":
            threading.Thread(target=watch,daemon=True).start()
        await server.serve(sockets=[sock])
    asyncio.run(serve())


if __name__=="__main__":
    main()
