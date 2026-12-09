"""Bounded media output with the upstream origin marker and frame clock."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from .engine.runtime.encoder import watermark_filter


def ffmpeg(*args):
    return [get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-v", "error", "-n", *map(str, args)]


def run_ffmpeg(*args, check=None):
    flags=getattr(subprocess,"CREATE_NO_WINDOW",0)
    if check is None:
        result=subprocess.run(ffmpeg(*args),capture_output=True,creationflags=flags)
        rc,errors=result.returncode,result.stderr
    else:
        check()
        with subprocess.Popen(ffmpeg(*args),stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,creationflags=flags) as process:
            try:
                while True:
                    check()
                    try:
                        _,errors=process.communicate(timeout=.2)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                check()
            except BaseException:
                if process.poll() is None:
                    process.kill()
                process.communicate()
                raise
            rc=process.returncode
    if rc:
        raise RuntimeError(errors.decode("utf8","replace")[-1200:] or "FFmpeg 媒体转换失败")


def marker(width):
    base = watermark_filter(width)
    if os.name == "nt":
        for name in ("arial.ttf", "segoeui.ttf"):
            font = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / name
            if font.is_file():
                path = font.as_posix().replace(":", "\\:")
                return base.replace("drawtext=", f"drawtext=fontfile='{path}':")
    return base


class OutputStream:
    """Consumes decoded [time,3,height,width] chunks. No full output tensor allocation."""
    def __init__(self, job, data, directory, check, preview=None):
        self.job, self.data, self.directory, self.check = job, data, directory, check
        self.width, self.height = data["width"] * 2, data["height"] * 2
        self.expected = data["expected_frames"]
        self.count = 0
        self.video = directory / "video.mp4"
        self.previous = None
        self.changed = False
        self.preview = preview

    def __enter__(self):
        self.errors = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(
                ffmpeg("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}",
                       "-r", 24, "-i", "pipe:0", "-an", "-vf", marker(self.width),
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", 18, "-movflags", "+faststart", self.video),
                stdin=subprocess.PIPE, stderr=self.errors, stdout=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except BaseException:
            self.errors.close()
            raise
        self.pool = None
        self.pending = None
        self.scheduled = 0
        return self

    def _write(self, images):
        for image in images:
            if self.previous is not None and not self.changed and not np.array_equal(self.previous, image):
                self.changed = True
            self.previous = image.copy() if not self.changed else None
            self.process.stdin.write(memoryview(image))
            self.count += 1
        return images[-1] if self.preview else None

    def _drain(self):
        if self.pending is None:
            return
        while not self.pending.done():
            self.check()
            try:
                self.pending.result(timeout=0.1)
            except FutureTimeout:
                continue
        last = self.pending.result()
        self.pending = None
        if self.preview:
            self.preview(last, self.count, self.expected)

    def __call__(self, frames):
        self.check()
        if tuple(frames.shape[1:]) != (3, self.height, self.width):
            raise ValueError(f"视频解码尺寸错误 {tuple(frames.shape)}")
        frames = frames[:self.expected - self.scheduled]
        if not len(frames):
            return
        if not frames.isfinite().all().item():
            raise ValueError("解码结果包含非有限数值")
        arr = frames.detach().float().clamp(-1, 1).add_(1).mul_(127.5).round_().byte().permute(0, 2, 3, 1).contiguous().cpu().numpy()
        self.scheduled += len(arr)
        self._drain()
        if frames.is_cuda and getattr(self.job, "placement", "compat") != "compat":
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=1)
            self.pending = self.pool.submit(self._write, arr)
        else:
            last = self._write(arr)
            if self.preview:
                self.preview(last, self.count, self.expected)

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self._drain()
            elif self.process.poll() is None:
                self.process.kill()
            if self.pool is not None:
                self.pool.shutdown(wait=True)
            self._finish(exc_type, exc)
        finally:
            # A failed preview, cancellation, or a broken encoder must also
            # release a worker currently blocked on the stdin pipe.
            if self.process.poll() is None:
                self.process.kill()
            if self.pool is not None:
                self.pool.shutdown(wait=True)
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            self.process.wait()
            self.errors.close()

    def _finish(self, exc_type, exc):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        deadline=time.monotonic()+60
        try:
            while True:
                if exc_type is None:
                    self.check()
                try:
                    rc=self.process.wait(timeout=.2)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic()>=deadline:
                        raise
        except BaseException:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            raise
        if rc and (exc_type is None or isinstance(exc, BrokenPipeError)):
            self.errors.seek(0)
            raise RuntimeError("视频编码失败 " + self.errors.read().decode("utf8", "replace")[-1000:])
        if exc_type is None:
            if self.count != self.expected:
                raise ValueError(f"应输出 {self.expected} 帧，实际 {self.count} 帧")
            if self.count > 1 and not self.changed:
                raise ValueError("解码结果无时间变化")

    def mux(self):
        self.check()
        if self.job.task == "editing" and not self.job.keep_audio:
            return self.video
        audio = self.job.video
        if self.job.task == "avatar":
            import soundfile as sf
            audio = self.directory / "drive.wav"
            values = self.data["audio"][0].T.cpu().numpy()
            values = np.pad(values, ((2000, 0), (0, 0)))[:self.expected * 2000]
            if values.shape != (self.expected * 2000, 2):
                raise ValueError("驱动音频与成片时间轴不一致")
            sf.write(audio, values, 48000, subtype="PCM_16")
        out = self.directory / "final.mp4"
        run_ffmpeg("-i", self.video, "-i", audio, "-map", "0:v:0", "-map",
                   "1:a:0" if self.job.task == "avatar" else "1:a:0?",
                   "-c:v", "copy", "-c:a", "aac", "-t", self.expected/24, "-movflags", "+faststart", out,
                   check=self.check)
        return out
