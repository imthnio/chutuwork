"""Local MiniMax H3 Ref2VA jobs, isolated from the web interpreter."""
import base64
import hashlib
import io
import json
import logging
import math
import os
import re
import secrets
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

if __package__:
    from . import gem_setup, h3_training
    from .chunks import downloadable
    from .gem_backend import LORA, checked
else:
    import gem_setup
    import h3_training
    from chunks import downloadable
    from gem_backend import LORA, checked

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent
VIDEO = re.compile(r"h3-[0-9a-f]{16}(?:-x[234])?\.mp4")
REF_VIDEO = re.compile(r"ref-[0-9a-f]{16}\.(?:mp4|webm|mov)")
REF_LIMIT = 80 * 1024**2
REF_QUOTA = 512 * 1024**2
FILES = {
    "dit": ("diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", 20970379616),
    "clip": ("text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", 27141342152),
    "video": ("vae/minimax_h3_video_vae_fp16.safetensors", 5207808496),
    "audio": ("vae/minimax_h3_audio_vae_fp32.safetensors", 605254808),
}
SIZES = {"640x352", "352x640", "512x512", "832x480", "480x832", "1344x768", "768x1344"}


class Selection(BaseModel):
    filenames: list[str] = Field(..., min_length=1, max_length=500)


class Training(BaseModel):
    name: str = Field(..., pattern=r"^[a-zA-Z0-9_-]{1,48}$")
    trigger: str = Field(..., min_length=1, max_length=150)
    images: list[str] = Field(..., min_length=2, max_length=31)
    # 老版本客户端始终把人设图放在第一位。
    targets_only: bool = False
    captions: list[str] = Field(default_factory=list, max_length=30)
    steps: int = Field(100, ge=1, le=2000)
    lr: float = Field(0.0001, ge=0.000001, le=0.001, allow_inf_nan=False)
    rank: Literal[4, 8, 16] = 16
    resolution: Literal[384, 512, 640] = 384
    task: Literal["t2va", "ref2va"] = "t2va"


class Job(BaseModel):
    images: list[str] = Field(default_factory=list, max_length=3)
    # 首尾帧模式（fl2va）：首帧 / 尾帧均可单独使用；与人物设定图、参考视频互斥。
    first_frame: str = Field("", max_length=8_000_000)
    last_frame: str = Field("", max_length=8_000_000)
    prompt: str = Field(..., min_length=1, max_length=3000)
    size: str = "640x352"
    hold: Literal[1, 2, 3, 4] = 3
    duration: float = Field(5, ge=5, le=15, allow_inf_nan=False)
    steps: int = Field(20, ge=12, le=35)
    seed: int = Field(-1, ge=-1, le=4294967295)
    anime: bool = True
    audio: bool = True
    lora: str = ""
    weight: float = Field(0.8, ge=0.05, le=1.5, allow_inf_nan=False)
    ref_video: str = ""


def frame_count(seconds):
    # H3 accepts 17k+5 frames at 24 fps. Match the UI, including halfway ties.
    return 5 + 17 * math.floor((seconds * 24 - 5) / 17 + 0.5)


def models(root):
    paths = {}
    folders = [root / "sd-models/minimax-h3", Path("/.autodl/Comfy-Org/MiniMax-H3"),
               Path("/.autodl-model/data/Comfy-Org/MiniMax-H3")]
    if os.getenv("H3_MODEL_DIR"):
        folders.insert(0, Path(os.environ["H3_MODEL_DIR"]))
    for key, (name, size) in FILES.items():
        for folder in folders:
            path = folder / name
            if path.is_file() and path.stat().st_size == size:
                paths[key] = str(path)
                break
    return paths


def decoder(root):
    return root / "sd-models/minimax-h3/taeh3.safetensors"


def prepare_preview(root):
    path = decoder(root)
    expected = "4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13"
    if path.exists() or path.is_symlink():
        return
    print("H3:85:安装轻量预览解码器（约 22 MB）")
    url = ("https://raw.githubusercontent.com/madebyollin/taehv/"
           "9055eee0391548d1787938d040a161cbe396bf98/safetensors/taeh3.safetensors")
    for prefix in ("", "https://gh-proxy.com/"):
        try:
            with urllib.request.urlopen(prefix + url, timeout=15) as response:
                data = response.read(22709753)
            if hashlib.sha256(data).hexdigest() != expected:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as target:
                target.write(data)
            return
        except OSError:
            continue
    print("Tiny decoder unavailable, using latent RGB previews")


def engine(root):
    path = root / "extensions/gem-comfy"
    python = path / ".venv/bin/python"
    node = "comfy_extras/nodes_minimax_h3.py"
    if python.is_file() and (path / node).is_file():
        return str(path), str(python)
    # Older enabled markers are empty. They relied on Gem's runtime record.
    for record in ("h3.enabled", "gem_runtime.json"):
        info = gem_setup.read_runtime(root / "config" / record)
        if info and (Path(info["comfy"]) / node).is_file():
            return info["comfy"], info["python"]
    return None


def remember_engine(root, runtime):
    marker = root / "config/h3.enabled"
    if marker.is_symlink() or marker.parent.is_symlink():
        raise RuntimeError("H3 启用记录不能是链接")
    comfy, python = runtime
    with tempfile.NamedTemporaryFile("w", dir=marker.parent, delete=False) as out:
        json.dump({"version": gem_setup.REV, "comfy": comfy, "python": python}, out)
    os.replace(out.name, marker)


def prompt(job):
    style = "日式二维手绘动画，细腻线稿、赛璐璐上色，动作连贯自然。" if job.anime else ""
    if job.first_frame or job.last_frame:
        if job.first_frame and job.last_frame:
            guide = "以第一帧为起始画面、最后一帧为结束画面，镜头从第一帧自然连贯地过渡到最后一帧。"
        elif job.first_frame:
            guide = "以第一帧作为起始画面，自然连贯地延续动作与镜头。"
        else:
            guide = "以最后一帧作为结束画面，自然连贯地发展到这一帧。"
        return (style + guide + "保持角色、服饰、场景与画风一致，动作流畅，不展示分镜、设定图或拼图。"
                + job.prompt.strip())
    if job.ref_video:
        if job.images:
            tags = "、".join(f"<Picture {i+1}>" for i in range(len(job.images)))
            return (style + f"参考 <Video 1> 的动作、镜头运动、构图和节奏，将视频中的主体人物替换为 {tags} 的同一角色，"
                    "保持脸型、发型、服饰和配色一致。不展示设定图或分屏。" + job.prompt.strip())
        return (style + "参考 <Video 1> 的动作、镜头运动、构图和节奏，将视频中的主体人物替换为分镜描述的角色。"
                + job.prompt.strip())
    if not job.images:
        return style + job.prompt.strip()
    tags = "、".join(f"<Picture {i+1}>" for i in range(len(job.images)))
    return (style + f"以 {tags} 为同一角色的人物设定，保持脸型、发型、服饰和配色一致。"
            "画面中只出现一个该角色，不展示设定图或分屏。" + job.prompt.strip())


def reference(data, label="人设图"):
    try:
        raw = base64.b64decode(data, validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            if (im.format not in {"JPEG", "PNG", "WEBP"} or min(im.size) < 32
                    or max(im.size) > 4096 or im.width * im.height > 8000000):
                raise ValueError()
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.thumbnail((1800, 1800))
            return rgb
    except (ValueError, OSError, Image.DecompressionBombError):
        raise HTTPException(422, f"请上传有效的 JPG、PNG 或 WebP {label}") from None


def install(app, state):
    root = state.repo_root
    output = root / "output_h3"
    loras = root / "output_h3_loras"
    ref_videos_dir = root / "config/h3-refs"
    enabled = root / "config/h3.enabled"

    latest = {}

    @app.get("/api/h3/preview/{key}")
    def preview(key: str):
        with state.lock:
            if key != state.h3_status.get("preview") or not latest:
                raise HTTPException(404, "预览已更新")
            return Response(latest["content"], media_type="image/webp", headers={"Cache-Control": "no-store"})

    @app.get("/h3.js")
    def script():
        return FileResponse(HERE / "h3.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/api/h3/status")
    def status():
        with state.lock:
            data = dict(state.h3_status, busy=state.busy() or state.download_status["state"] == "running")
        found = models(root)
        missing = [v[0] for k, v in FILES.items() if k not in found]
        videos = []
        for path in output.glob("h3-*.mp4"):
            try:
                if VIDEO.fullmatch(path.name) and not path.is_symlink() and path.is_file():
                    videos.append((path.stat().st_mtime_ns, path.name))
            except FileNotFoundError:
                continue
        videos.sort(reverse=True)
        names = sorted(p.name for p in loras.glob("*") if LORA.fullmatch(p.name)
                       and p.is_file() and not p.is_symlink() and not p.name.startswith("."))
        return dict(data, missing=missing, disabled=not enabled.is_file(), engine=bool(engine(root)),
                    videos=[name for _, name in videos], loras=names)

    @app.get("/api/h3/lora/{name}")
    def lora(name: str, start: int | None = None, version: str = ""):
        return downloadable(checked(loras, LORA, name), start, version)

    @app.delete("/api/h3/lora/{name}")
    @state.idle_files
    def delete_lora(name: str):
        checked(loras, LORA, name).unlink()
        return {"ok": True}

    @app.get("/api/h3/video/{name}")
    def video(request: Request, name: str, download: bool = False,
              start: int | None = None, version: str = ""):
        path = checked(output, VIDEO, name)
        if download and start is not None:
            return downloadable(path, start, version)
        header = request.headers.get("range")
        if not header:
            return FileResponse(path, media_type="video/mp4", headers={"Accept-Ranges": "bytes"},
                                filename=name if download else None)
        # Starlette 0.26 does not implement byte ranges. Safari probes bytes 0-1.
        size = path.stat().st_size
        match = re.fullmatch(r"bytes=([0-9]{0,18})-([0-9]{0,18})", header)
        if not match or not any(match.groups()):
            raise HTTPException(416, headers={"Content-Range": f"bytes */{size}"})
        first, last = match.groups()
        start = int(first) if first else max(0, size-int(last))
        end = min(size-1, int(last)) if first and last else size-1
        if start > end:
            raise HTTPException(416, headers={"Content-Range": f"bytes */{size}"})

        def chunks():
            with path.open("rb") as stream:
                stream.seek(start)
                left = end-start+1
                while left:
                    data = stream.read(min(left, 256*1024))
                    if not data:
                        break
                    yield data
                    left -= len(data)

        headers = {"Accept-Ranges": "bytes", "Content-Length": str(end-start+1),
                   "Content-Range": f"bytes {start}-{end}/{size}"}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="{name}"'
        return StreamingResponse(chunks(), status_code=206, media_type="video/mp4", headers=headers)

    @app.post("/api/h3/cadence/{name}/{hold}")
    def cadence(name: str, hold: int):
        if hold not in (2, 3, 4):
            raise HTTPException(422, "分拍参数无效")
        with state.files_lock, state.lock:
            if state.busy() or state.download_status["state"] == "running":
                raise HTTPException(409, "请等待当前任务结束")
            source = checked(output, VIDEO, name)
            if "-x" in name:
                raise HTTPException(422, "请从原片生成分拍版")
            dest = output / f"{source.stem}-x{hold}.mp4"
            if dest.is_symlink():
                raise HTTPException(409, "输出路径异常")
            if dest.is_file():
                return {"name": dest.name}
            runtime = engine(root)
            if not runtime:
                raise HTTPException(409, "请先启用 H3 运行环境")
            current = state.h3_status = {"state": "running", "mode": "cadence",
                                         "message": f"正在导出一拍{hold}", "progress": 0}
            state.h3_proc = None

        def convert():
            proc = None
            try:
                with tempfile.TemporaryDirectory(dir=output) as tmp:
                    temp = Path(tmp) / "held.mp4"
                    cmd = [runtime[1], str(HERE / "h3_cadence.py"), str(source), str(temp), str(hold)]
                    proc = state.launch("h3", cmd, os.environ.copy())
                    if proc is None:
                        return
                    with proc:
                        proc.communicate()
                    with state.lock:
                        if current["state"] == "running":
                            if proc.returncode:
                                raise RuntimeError("Cadence conversion failed")
                            temp.replace(dest)
                            current.update(state="done", progress=100, message="分拍版已保存")
            except Exception:
                logger.exception("H3 后台任务失败")
                with state.lock:
                    if current["state"] == "running":
                        current.update(state="error", message="分拍导出失败，请检查原片或磁盘空间")
            finally:
                with state.lock:
                    if state.h3_proc is proc:
                        state.h3_proc = None

        state.run_worker("h3", convert)
        return {"ok": True}

    @app.delete("/api/h3/video/{name}")
    @state.idle_files
    def delete(name: str):
        checked(output, VIDEO, name).unlink()
        return {"ok": True}

    @app.post("/api/h3/videos/batch_delete")
    @state.idle_files
    def batch_delete_videos(payload: Selection):
        paths = [checked(output, VIDEO, name) for name in dict.fromkeys(payload.filenames)]
        for path in paths:
            path.unlink()
        return {"deleted": len(paths)}

    @app.post("/api/h3/videos/zip")
    def zip_videos(payload: Selection):
        stream = tempfile.TemporaryFile()  # noqa: SIM115
        try:
            with state.files_lock, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
                for name in dict.fromkeys(payload.filenames):
                    archive.write(checked(output, VIDEO, name), name)
            size = stream.tell()
            stream.seek(0)
            return StreamingResponse(
                iter(lambda: stream.read(1024**2), b""),
                media_type="application/zip",
                headers={
                    "Content-Length": str(size),
                    "Content-Disposition": 'attachment; filename="MiniMax-H3-videos.zip"',
                },
                background=BackgroundTask(stream.close),
            )
        except Exception:
            stream.close()
            raise

    def reference_folder():
        if ref_videos_dir.parent.is_symlink() or ref_videos_dir.is_symlink():
            raise HTTPException(409, "参考视频目录不能是链接")
        return ref_videos_dir

    @app.delete("/api/h3/ref_video/{key}")
    def remove_reference(key: str):
        with state.files_lock, state.lock:
            if state.busy():
                raise HTTPException(409, "请等任务结束后再移除参考视频")
            checked(reference_folder(), REF_VIDEO, key).unlink()
        return {"ok": True}

    @app.post("/api/h3/upload_ref_video")
    async def upload_ref_video(request: Request, filename: str = "ref.mp4"):
        ext = Path(filename).suffix.lower()
        if ext not in {".mp4", ".webm", ".mov"}:
            raise HTTPException(422, "仅支持上传 MP4、WebM 或 MOV 参考视频")
        with state.lock:
            if state.busy() or state.uploads:
                raise HTTPException(409, "已有任务或上传进行中，请稍后再试")
            folder = reference_folder()
            folder.mkdir(mode=0o700, exist_ok=True)
            used = 0
            cutoff = time.time() - 86400
            for old in folder.glob("ref-*"):
                if not REF_VIDEO.fullmatch(old.name) or old.is_symlink() or not old.is_file():
                    continue
                stat = old.stat()
                if stat.st_mtime < cutoff:
                    old.unlink(missing_ok=True)
                else:
                    used += stat.st_size
            state.uploads += 1
        key = f"ref-{secrets.token_hex(8)}{ext}"
        written = 0
        try:
            # 收齐并检查文件头后才发布，断开连接时由上下文管理器清理。
            with tempfile.NamedTemporaryFile(dir=folder) as f:
                async for chunk in request.stream():
                    written += len(chunk)
                    if written > REF_LIMIT:
                        raise HTTPException(413, "参考视频不能超过 80 MB")
                    if written + used > REF_QUOTA:
                        raise HTTPException(413, "临时参考视频已超过 512 MB，请先移除旧视频")
                    f.write(chunk)
                f.seek(0)
                header = f.read(12)
                webm = header.startswith(bytes.fromhex("1a45dfa3"))
                movie = header[4:8] in {b"ftyp", b"moov", b"mdat", b"wide", b"free"}
                if written < 1024 or not (webm if ext == ".webm" else movie):
                    raise HTTPException(422, "参考视频文件无效或格式不符")
                (folder / key).hardlink_to(f.name)
        finally:
            with state.lock:
                state.uploads -= 1
        return {"id": key, "name": Path(filename).name}

    @app.post("/api/h3/stop")
    def stop():
        return state.stop("h3")

    def launch(job=None):
        setup = job is None
        training = isinstance(job, Training)
        with state.files_lock, state.lock:
            if state.busy() or state.download_status["state"] == "running":
                raise HTTPException(409, "已有任务运行中，请稍后再试")
            paths = models(root)
            if len(paths) != len(FILES):
                raise HTTPException(409, "缺少 H3 权重，请检查公盘或 H3_MODEL_DIR")
            runtime = engine(root)
            if not setup:
                if not runtime or not enabled.is_file():
                    raise HTTPException(409, "请先启用 H3")
                if training:
                    if not state.musubi_python.is_file():
                        raise HTTPException(409, "缺少 Musubi 环境，请重新运行工作台安装脚本")
                    if not h3_training.metadata():
                        raise HTTPException(409, "缺少 H3 分词器或配置，请检查公盘或 H3_CONFIG_DIR")
                    if (not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", job.name)
                            or not job.trigger.strip() or any(len(c)>500 for c in job.captions)):
                        raise HTTPException(422, "请填写角色触发词，单张描述最多 500 字")
                    if job.targets_only and job.task != "t2va":
                        raise HTTPException(422, "参考图一致性模式需要一张人设图")
                    count = len(job.images) if job.targets_only else len(job.images) - 1
                    if not 2 <= count <= 30:
                        raise HTTPException(422, "请提供 2–30 张目标图")
                    if job.captions and len(job.captions) != count:
                        raise HTTPException(422, "请为每张目标图提供一条描述")
                    loras.mkdir(exist_ok=True)
                else:
                    if not job.prompt.strip() or job.size not in SIZES:
                        raise HTTPException(422, "请填写动作描述并选择画幅")
                    keyed = bool(job.first_frame or job.last_frame)
                    if keyed and job.images:
                        raise HTTPException(422, "首尾帧模式与人物设定图不能同时使用，请移除其中一种")
                    if keyed and job.ref_video:
                        raise HTTPException(422, "首尾帧模式与参考视频不能同时使用，请移除其中一种")
                    ref_vid_path = str(checked(reference_folder(), REF_VIDEO, job.ref_video)) if job.ref_video else ""
                    if job.lora:
                        job.lora = str(checked(loras, LORA, job.lora))
                    if job.seed < 0:
                        job.seed = secrets.randbits(32)
                    output.mkdir(exist_ok=True)
                images = [reference(x) for x in job.images]
                first_image = reference(job.first_frame, "首帧图片") if isinstance(job, Job) and job.first_frame else None
                last_image = reference(job.last_frame, "尾帧图片") if isinstance(job, Job) and job.last_frame else None
            latest.clear()
            current = state.h3_status = {"state": "running", "message": "正在准备", "progress": 0,
                                         "mode": "train" if training else "enable" if setup else "video",
                                         "seed": getattr(job, "seed", None)}
            state.h3_proc = None

        def worker():
            error = "生成失败，请查看工作台日志" if not setup else "安装失败，请检查 ComfyUI 环境与网络"
            if training:
                error = "训练失败，请检查显存、训练环境和日志"
            proc = None
            try:
                with tempfile.TemporaryDirectory(dir=root / "config") as tmp:
                    if setup:
                        cmd = [sys.executable, "-u", str(HERE / "h3_backend.py"), str(root)]
                    else:
                        if job is None:
                            raise RuntimeError("H3 任务参数缺失")
                        refs = []
                        for i, image in enumerate(images):
                            path = Path(tmp) / f"{i}.png"
                            image.save(path)
                            refs.append(str(path))
                        first_path = last_path = ""
                        if first_image is not None:
                            path = Path(tmp) / "first_frame.png"
                            first_image.save(path)
                            first_path = str(path)
                        if last_image is not None:
                            path = Path(tmp) / "last_frame.png"
                            last_image.save(path)
                            last_path = str(path)
                        params = job.model_dump(exclude={"images", "prompt", "first_frame", "last_frame"})
                        params.update(images=refs, models=paths, first_frame=first_path, last_frame=last_path)
                        if training:
                            assert isinstance(job, Training)
                            dest = loras / (job.name + "-" + secrets.token_hex(6) + ".safetensors")
                            temp = Path(tmp) / "trained.safetensors"
                            params.update(root=str(root), metadata=h3_training.metadata())
                            python, script = str(state.musubi_python), "h3_training.py"
                        else:
                            assert isinstance(job, Job)
                            if runtime is None:
                                raise RuntimeError("H3 运行环境不可用")
                            dest = output / ("h3-" + secrets.token_hex(8) + ".mp4")
                            temp = Path(tmp) / "render.mp4"
                            params.update(comfy=runtime[0], frames=frame_count(job.duration),
                                          text=prompt(job), decoder=str(decoder(root)),
                                          ref_video=ref_vid_path,
                                          preview=str(Path(tmp) / "preview.webp"))
                            python, script = runtime[1], "h3_worker.py"
                        params["output"] = str(temp)
                        config = Path(tmp) / "job.json"
                        config.write_text(json.dumps(params))
                        cmd = [python, "-u", str(HERE / script), str(config)]
                    proc = state.launch("h3", cmd, dict(os.environ, OMP_NUM_THREADS="4"))
                    if proc is None:
                        return
                    with proc:
                        for line in proc.stdout:
                            with state.lock:
                                if current["state"] != "running":
                                    continue
                                if line.startswith("PREVIEW:"):
                                    latest["content"] = (Path(tmp) / "preview.webp").read_bytes()
                                    current.update(preview=secrets.token_hex(8), step=int(line.split(":")[1]))
                                elif training and (match := re.search(r"steps:.*?\|\s*(\d+)/(\d+)", line)):
                                    n, total = map(int, match.groups())
                                    if n and total:
                                        current.update(progress=30+int(68*n/total),
                                                       message=f"训练 H3 LoRA · {n} / {total} 步")
                                elif line.startswith("H3:"):
                                    parts = line.strip().split(":", 2)
                                    if len(parts) == 3 and parts[1].isdigit():
                                        current.update(progress=int(parts[1]), message=parts[2])
                                elif line.startswith("GEM:"):
                                    current.update(message=line[4:].strip())
                                elif line.startswith("FAIL:"):
                                    error = line[5:].strip()
                                elif "out of memory" in line.lower():
                                    error = "显存不足，请缩小画幅、缩短时长或减少参考图"
                                elif line.strip():
                                    print("[H3]", line.strip()[:500], file=sys.stderr, flush=True)
                    with state.lock:
                        if current["state"] != "running":
                            return
                        if proc.returncode:
                            raise RuntimeError(f"H3 exit {proc.returncode}")
                        if setup:
                            selected = engine(root)
                            if not selected:
                                raise RuntimeError("H3 nodes unavailable")
                            remember_engine(root, selected)
                        else:
                            if job is None:
                                raise RuntimeError("H3 任务参数缺失")
                            temp.replace(dest)
                            if isinstance(job, Job) and job.hold > 1:
                                held = Path(tmp) / "held.mp4"
                                held.replace(output / f"{dest.stem}-x{job.hold}.mp4")
                        if training:
                            current.update(trained=dest.name)
                        message = "训练完成，可在视频页选择 " + dest.name if training else "视频已生成"
                        current.update(state="done", progress=100, message="已启用 H3" if setup else message)
            except Exception:
                logger.exception("H3 后台任务失败")
                with state.lock:
                    if current["state"] == "running":
                        current.update(state="error", message=error)
            finally:
                with state.lock:
                    if state.h3_proc is proc:
                        state.h3_proc = None
                    if state.h3_status is current:
                        current.pop("preview", None)
                        latest.clear()

        state.run_worker("h3", worker)
        return {"ok": True}

    @app.post("/api/h3/enable")
    def enable():
        return launch()

    @app.post("/api/h3/train")
    def start_training(job: Training):
        return launch(job)

    @app.post("/api/h3/start")
    def start(job: Job):
        return launch(job)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if not engine(root):
        gem_setup.engine(root, managed_only=True)
    prepare_preview(root)
