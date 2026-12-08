"""Pinned local exports, offline discovery and resumable verified downloads."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import threading
import time
from contextlib import contextmanager

LOCK = json.loads(Path(__file__).with_name("models.lock.json").read_text(encoding="utf8"))
MODELS = ("editing-mini", "avatar-mini", "editing-pro", "avatar-pro")


class Interrupted(InterruptedError):
    pass


class DiskSpaceError(OSError):
    pass


def file_size(path):
    try:
        info=path.stat()
    except FileNotFoundError:
        return None
    return info.st_size if stat.S_ISREG(info.st_mode) else None


def partial_size(part, expected):
    if part.is_symlink():
        return 0
    size=file_size(part) or 0
    return size if size<=expected else 0


# The locked T5Gemma index assigns encoder weights exclusively to shards 1–4.
# Keep the original verified index and derive a private loader view. Do not
# rewrite shared weights or assume a custom model follows this layout.
TEXT_INDEX = "local/text_encoder/model.safetensors.index.json"
DECODER_ONLY = frozenset(f"local/text_encoder/model-{i:05d}-of-00009.safetensors" for i in range(5, 10))
COMPACT_DIGEST = "git:cba4e630b6d649b8aa1066868e24a98597ac92b7"


def compact_supported():
    return any(f["path"] == TEXT_INDEX and f["digest"] == COMPACT_DIGEST for f in LOCK["files"])


def encoder_index(index):
    raw = index.read_bytes()
    data = json.loads(raw)
    mapping = data["weight_map"]
    identity = "git:" + hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if identity == COMPACT_DIGEST:
        mapping = {key: name for key, name in mapping.items() if key.startswith("model.encoder.")}
        if set(mapping.values()) != {f"model-{i:05d}-of-00009.safetensors" for i in range(1, 5)}:
            raise ValueError("T5Gemma 编码器索引与锁定版本不匹配")
        return mapping, True
    return mapping, False


def export_precision(model, precision):
    if precision in ("int6", "int4") and model.endswith("-mini"):
        return "quantized"
    if precision not in ("bf16", "quantized"):
        raise ValueError("INT6 和 INT4 仅适用于 Mini 主干，Pro 已使用校准 W4A8")
    return precision


def files_for(model: str, precision="quantized", *, full_text=False):
    precision = export_precision(model, precision)
    if model not in MODELS:
        raise ValueError("模型或精度不存在")
    task = model.split("-")[0]
    compact = not full_text and compact_supported()
    for item in LOCK["files"]:
        p = item["path"]
        if compact and p in DECODER_ONLY:
            continue
        if "/backbone/" in p and not p.startswith(f"{model}/backbone/{precision}/"):
            continue
        if p.startswith("refiner/") and not p.startswith(f"refiner/{task}/"):
            continue
        if task != "avatar" and p.startswith(("local/wav2vec/", "audio_vae/")):
            continue
        yield item


def cached_path(item, cache=None):
    if not cache:
        return None
    repo = item["repo"]
    folders = Path(cache) / ("models--" + repo.replace("/", "--")) / "snapshots"
    p = folders / LOCK["revisions"][repo] / item["source"]
    return p if file_size(p) == item["size"] else None


def scan(root, model, precision="quantized"):
    root = Path(root)
    entries = list(files_for(model, precision))
    missing = []
    partial = 0
    for f in entries:
        path = root / f["path"]
        if file_size(path) != f["size"]:
            missing.append(f)
            partial+=partial_size(path.with_name(path.name+".part"),f["size"])
    return dict(model=model, count=len(entries), total=sum(f["size"] for f in entries),
                missing=[x["path"] for x in missing], needed=sum(x["size"] for x in missing)-partial, partial=partial,
                ready=not missing)


def digest(path, item, stop=None, report=None):
    kind, expected = item["digest"].split(":")
    h = hashlib.sha256() if kind == "sha256" else hashlib.sha1(b"blob %d\0" % item["size"])
    with path.open("rb") as src:
        while chunk := src.read(4 << 20):
            if stop and stop.is_set():
                raise Interrupted("已暂停校验")
            h.update(chunk)
            if report:
                report(src.tell())
    return h.hexdigest() == expected


@contextmanager
def acquire_part(part, size, stop, update):
    from filelock import FileLock, Timeout
    lock=FileLock(str(part)+".lock")
    while not stop.is_set():
        try:
            lock.acquire(timeout=.5)
            break
        except Timeout:
            update("waiting",partial_size(part,size))
    else:
        raise Interrupted("已暂停")
    try:
        yield
    finally:
        lock.release()


def ensure_file(root, item, stop, notify, token=None, cache=None, verify=False):
    import requests
    target = root / item["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("目标文件不能指向模型目录之外")
    part = target.with_name(target.name + ".part")
    size = item["size"]
    def update(stage, amount):
        notify({"path": item["path"], "stage": stage, "bytes": amount, "size": size})
    def complete():
        if file_size(part)!=size:
            return False
        if not digest(part,item,stop,lambda n:update("verify",n)):
            part.unlink()
            return False
        if stop.is_set():
            raise Interrupted("已暂停，保留下载进度")
        os.replace(part,target)
        update("done",size)
        return True
    with acquire_part(part,size,stop,update):
        if stop.is_set():
            raise Interrupted("已暂停")
        if file_size(target) == size:
            if not verify or digest(target, item, stop, lambda n: update("verify", n)):
                update("cached", size)
                return
        if part.is_symlink() or (file_size(part) or 0)>size:
            part.unlink()
        if complete():
            return
        offset=partial_size(part,size)
        needed=size-offset
        if needed>shutil.disk_usage(target.parent).free:
            raise DiskSpaceError(f"可用磁盘空间不足，还需 {needed / 2**30:.2f} GiB")
        old = cached_path(item, cache)
        if old and digest(old, item, stop):
            # A failed prefix check triggers one clean copy of the verified cache.
            for start in (offset,0) if offset else (0,):
                with old.open("rb") as src, part.open("ab" if start else "wb") as out:
                    src.seek(start)
                    while chunk:=src.read(4<<20):
                        if stop.is_set():
                            raise Interrupted("已暂停，保留下载进度")
                        out.write(chunk)
                        update("copy",out.tell())
                if complete():
                    return
        repo = item["repo"]
        url = f"https://huggingface.co/{repo}/resolve/{LOCK['revisions'][repo]}/{item['source']}"
        headers = {"Accept-Encoding": "identity", "User-Agent": "ViduS3-T8/0.1"}
        if token:
            headers["Authorization"] = "Bearer " + token
        last_error = ""
        attempt = 0
        high_water = part.stat().st_size if part.exists() else 0
        while attempt < 12:
            if stop.is_set():
                raise Interrupted("已暂停")
            offset = part.stat().st_size if part.exists() else 0
            if offset > size:
                raise ValueError("临时文件尺寸异常 " + item["path"])
            try:
                if offset < size:
                    request_headers = dict(headers)
                    if offset:
                        request_headers["Range"] = f"bytes={offset}-"
                    with requests.get(url, headers=request_headers, stream=True, timeout=(20, 90)) as r:
                        if r.status_code in (401, 403):
                            if r.history and attempt < 3:
                                raise requests.ConnectionError("temporary signed URL failure")
                            raise PermissionError(f"{repo} 访问被拒绝，请检查 Hugging Face 登录和模型许可")
                        if r.status_code in (404,410) and not r.history:
                            raise ValueError(f"{repo} 未找到固定版本文件 {item['source']} (HTTP {r.status_code})")
                        if r.status_code not in (200, 206):
                            raise requests.ConnectionError(f"HTTP {r.status_code}")
                        if r.status_code == 206:
                            span=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",r.headers.get("Content-Range",""))
                            if not span or not offset==int(span[1])<=int(span[2])<int(span[3])==size:
                                raise requests.ConnectionError("Content-Range mismatch")
                        # A server may ignore Range. Rewrite from byte zero while keeping
                        # the old tail available if a full-response retry is interrupted.
                        mode = ("ab" if r.status_code==206 else "r+b") if offset else "wb"
                        update("download", offset)
                        with part.open(mode) as out:
                            for chunk in r.iter_content(2 << 20):
                                if stop.is_set():
                                    raise Interrupted("已暂停，保留下载进度")
                                if out.tell() + len(chunk) > size:
                                    raise ValueError("服务端文件尺寸不符 " + item["path"])
                                out.write(chunk)
                                update("download", max(offset,out.tell()))
                if part.stat().st_size != size:
                    raise requests.ConnectionError("short read")
                if not complete():
                    raise requests.ConnectionError("checksum mismatch")
                return
            except requests.RequestException as err:
                last_error = str(err) if type(err) is requests.ConnectionError and len(str(err)) < 60 else type(err).__name__
                current=part.stat().st_size if part.exists() else 0
                attempt = 1 if current > high_water else attempt + 1
                high_water=max(current,high_water)
                update("retry",current)
                if stop.wait(min(2 ** (attempt-1), 25)):
                    raise Interrupted("已暂停")
        raise RuntimeError(f"下载失败 {item['path']} ({last_error})")


def download(root, models, *, precision="quantized", token=None, cache=None, stop=None,
             notify=lambda event: None, workers=5, verify=False, full_text=False):
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    stop = stop or threading.Event()
    if token is None:
        try:
            from huggingface_hub import get_token
            token = get_token()
        except ImportError:
            token = os.environ.get("HF_TOKEN")
    if not cache:
        try:
            from huggingface_hub.constants import HF_HUB_CACHE
            cache=HF_HUB_CACHE
        except ImportError:
            cache=os.environ.get("HF_HUB_CACHE") or Path.home()/".cache/huggingface/hub"
    items = {}
    for m in models:
        for f in files_for(m, precision, full_text=full_text):
            items.setdefault(f["path"], f)
    need = 0
    for name, f in items.items():
        p = root / name
        if file_size(p) != f["size"]:
            part = p.with_name(p.name + ".part")
            downloaded=partial_size(part,f["size"])
            # A second process may have just promoted its completed partial.
            if file_size(p)!=f["size"]:
                need+=f["size"]-downloaded
    if need > shutil.disk_usage(root).free:
        raise DiskSpaceError(f"可用磁盘空间不足，还需 {need / 2**30:.2f} GiB")
    errors = []
    with ThreadPoolExecutor(max_workers=max(1, min(12, workers))) as pool:
        futures = {pool.submit(ensure_file, root, item, stop, notify, token, cache, verify): name
                   for name, item in items.items()}
        for future in as_completed(futures):
            try:
                future.result()
            except Interrupted:
                stop.set()
                for f in futures:
                    f.cancel()
                raise
            except Exception as err:
                message=str(err) if isinstance(err,(ValueError,RuntimeError,PermissionError,DiskSpaceError)) else type(err).__name__
                errors.append(f"{futures[future]} — {message}")
                notify({"stage": "error", "path": futures[future], "message": message})
    if errors:
        raise RuntimeError("\n".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--full-text", action="store_true", help="Include optional T5Gemma decoder shards")
    args = parser.parse_args()
    previous = {}
    def display(event):
        k = event["path"]
        if event["stage"] not in ("verify", "download") or time.monotonic() - previous.get(k, 0) > 60:
            print(json.dumps(event, ensure_ascii=False), flush=True)
            previous[k] = time.monotonic()
    download(args.root, args.models, notify=display, workers=args.workers, verify=args.verify, full_text=args.full_text)
