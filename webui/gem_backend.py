"""Studio routes for optional Anima-Gem generation and LoRA training."""

import base64
import binascii
import io
import json
import os
import re
import secrets
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

if __package__:
    from .artists import artist_tags, load_artists, normalize_artists
    from .chunks import downloadable
    from .gem_setup import configured, read_runtime
else:
    from artists import artist_tags, load_artists, normalize_artists
    from chunks import downloadable
    from gem_setup import configured, read_runtime

HERE = Path(__file__).resolve().parent
INPUT = re.compile(r"[0-9a-f]{32}\.jpg")
INPUT_QUOTA = 512 * 1024**2
VALID = re.compile(r"(?:[\w -]{1,60}--)?(?:verify-v1|studio-[a-f0-9]{16})_\d+_\.png")
LORA = re.compile(r"[^\x00-\x1f/\\<>:\"|?*]{1,180}\.safetensors", re.IGNORECASE)
SIZES = {
    "1024x1024", "896x1152", "1152x896", "832x1216", "1216x832",
    "896x1120", "1120x896", "768x1344", "1344x768", "1536x640",
}
# Anima 官方推荐负向词（并补上 Anima-Gem 的 score_1–3 与防草图/厚描边词）。
# 与 gem.js 的页面默认值、gem_workflow.json 的默认节点保持一致。
DEFAULT_NEGATIVE = (
    "worst quality, low quality, score_1, score_2, score_3, artist name, "
    "blurry, jpeg artifacts, chromatic aberration, watermark, signature, text, "
    "sketch, monochrome, greyscale, unfinished, draft, flat white background, "
    "thick outlines, heavy lineart, bold lines, dark outlines, comic outlines, "
    "3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, "
    "bad hands, extra fingers, fused fingers, missing fingers, mutated hands, "
    "deformed eyes"
)


class Selection(BaseModel):
    filenames: list[str] = Field(..., min_length=1, max_length=1000)


class Rename(BaseModel):
    old_name: str
    new_name: str


class Upload(BaseModel):
    data: str = Field(..., max_length=2000000)


class Job(BaseModel):
    # 与 index.html 的小白默认为同一套参数，直接调用接口也不会退回旧值。
    prompt: str = Field(..., min_length=1, max_length=4000)
    negative: str = Field(DEFAULT_NEGATIVE, max_length=4000)
    size: str = "1344x768"
    seed: int = Field(-1, ge=-1, le=4294967295)
    steps: int = Field(28, ge=8, le=50)
    # Anima-Gem 模型卡推荐 CFG 3.5–5.0；页面为日漫细线条取 4.0。
    cfg: float = Field(4.0, ge=1, le=10, allow_inf_nan=False)
    reference: str = ""
    reference_2: str = ""
    denoise: float = Field(0.5, ge=0.1, le=1, allow_inf_nan=False)
    # img2img keeps the original VAE redraw. snapref applies the SnapRef v3
    # reference adapter; strength is the linear per-picture weight of the
    # simple SnapRef node (1.0 = as trained, 0 = off, 2 = twice).
    ref_engine: Literal["img2img", "snapref"] = "img2img"
    snap_mode: Literal["cs", "char", "style"] = "cs"
    snap_strength: float = Field(1.0, ge=0.0, le=2.0, allow_inf_nan=False)
    snap_strength_2: float = Field(1.0, ge=0.0, le=2.0, allow_inf_nan=False)
    snap_fidelity: float = Field(1.0, ge=0.0, le=1.0, allow_inf_nan=False)
    snap_two: bool = False
    lora: str = ""
    weight: float = Field(0.65, ge=0.05, le=1.5, allow_inf_nan=False)
    upscale: Literal[1, 2, 4] = 1
    count: int = Field(2, ge=1, le=20)


class Training(BaseModel):
    name: str = Field(..., max_length=48, pattern=r"^[A-Za-z0-9_-]+$")
    trigger: str = Field(..., min_length=1, max_length=200)
    steps: int = Field(240, ge=1, le=3000)
    rank: Literal[4, 8, 16] = 8
    resolution: Literal[512, 768] = 768
    lr: float = Field(0.0001, ge=0.00001, le=0.001, allow_inf_nan=False)
    images: list[str] = Field(..., min_length=1, max_length=80)
    captions: list[str] = Field(default_factory=list, max_length=80)


def checked(directory, pattern, name):
    if (
        not name
        or name.startswith(".")
        or Path(name).name != name
        or not pattern.fullmatch(name)
    ):
        raise HTTPException(404, "文件不存在或已过期，请重新选择")
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise HTTPException(404, "文件不存在或已过期，请重新选择")
    return path


def install(app, state):
    root = state.repo_root
    incoming = root / "config/gem-inputs"
    loras = root / "output_anima_loras"

    def input_folder():
        if incoming.parent.is_symlink() or incoming.is_symlink() or incoming.is_mount():
            raise HTTPException(409, "临时图片目录不能是链接或独立挂载点")
        return incoming

    def output():
        info = configured(root) or read_runtime(root / "config/gem_runtime.json")
        comfy = Path(info["comfy"]) if info else root / "extensions/gem-comfy"
        return comfy / "output/Anima-Gem"

    @app.get("/api/gem/image/{name}")
    def image(name: str, start: int | None = None, version: str = ""):
        path = checked(output(), VALID, name)
        if start is not None:
            return downloadable(path, start, version)
        return FileResponse(
            path,
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.get("/api/gem/lora/{name}")
    def download(name: str, start: int | None = None, version: str = ""):
        return downloadable(checked(loras, LORA, name), start, version)

    @app.get("/api/gem/settings/{name}")
    def settings(name: str):
        path = checked(output(), VALID, name)
        try:
            with Image.open(path) as im:
                return read_settings(im)
        except (OSError, KeyError, TypeError, IndexError, ValueError, RecursionError, Image.DecompressionBombError):
            raise HTTPException(422, "图片未保存完整的生成参数，无法复用") from None

    def read_settings(im):
        meta = json.loads(im.info.get("gem", "{}"))
        if "settings" in meta:
            s = meta["settings"]
            return {
                "Prompt": s["prompt"],
                "Neg": s["negative"],
                "Size": s["size"],
                "Seed": s["seed"],
                "Steps": s["steps"],
                "Cfg": s["cfg"],
                "Lora": meta["lora"],
                "Weight": meta["weight"],
                "Denoise": meta["denoise"],
                "Upscale": str(s.get("upscale", 1)),
                "hadReference": meta["reference"],
                "RefEngine": meta.get("method", "img2img"),
                "SnapMode": meta.get("snap_mode", "cs"),
                "SnapStrength": meta.get("snap_strength", 1.0),
                "SnapStrength2": meta.get("snap_strength_2", 1.0),
                "SnapFidelity": meta.get("snap_fidelity", 1.0),
                "SnapTwo": bool(meta.get("snap_two", False)),
                "SnapReferences": int(meta.get("snap_references", 0)),
            }
        w = {
            n["id"]: n["widgets_values"]
            for n in json.loads(im.info["workflow"])["nodes"]
        }
        return {
            "Prompt": w[4][0],
            "Neg": w[5][0],
            "Size": f"{w[6][0]}x{w[6][1]}",
            "Seed": w[7][0],
            "Steps": w[7][2],
            "Cfg": w[7][3],
            "Lora": "",
            "Weight": 0.8,
            "Denoise": 0.5,
            "Upscale": "1",
            "hadReference": False,
            "RefEngine": "img2img",
            "SnapMode": "cs",
            "SnapStrength": 1.0,
            "SnapStrength2": 1.0,
            "SnapFidelity": 1.0,
            "SnapTwo": False,
            "SnapReferences": 0,
        }

    def files(folder, pattern):
        entries = []
        for path in folder.glob("*"):
            try:
                if (
                    not path.name.startswith(".")
                    and pattern.fullmatch(path.name)
                    and not path.is_symlink()
                    and path.is_file()
                ):
                    entries.append((path.stat().st_mtime_ns, path.name))
            except FileNotFoundError:
                continue
        return [name for _, name in sorted(entries, reverse=True)]

    def lora_details():
        items = []
        if not loras.is_dir():
            return items
        for path in loras.glob("*"):
            try:
                if (
                    not path.name.startswith(".")
                    and LORA.fullmatch(path.name)
                    and not path.is_symlink()
                    and path.is_file()
                ):
                    st = path.stat()
                    items.append((
                        st.st_mtime_ns,
                        {
                            "name": path.name,
                            "size_mb": f"{st.st_size / (1024 * 1024):.1f}",
                            "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)),
                        },
                    ))
            except FileNotFoundError:
                continue
        return [item for _, item in sorted(items, key=lambda x: x[0], reverse=True)][:200]

    @app.get("/api/gem/status")
    def status(all_images: bool = False):
        with state.lock:
            data = dict(state.gem_status)
            data["busy"] = state.busy() or state.download_status["state"] == "running"
        data["ready"] = bool(configured(root))
        items = files(output(), VALID)
        data["images"] = items if all_images else items[:1]
        data["count"] = len(items)
        lora_meta = lora_details()
        data["loras"] = [x["name"] for x in lora_meta]
        data["lora_items"] = lora_meta
        return data

    @app.post("/api/gem/loras/batch_delete")
    @state.idle_files
    def remove_loras(payload: Selection):
        paths = [
            checked(loras, LORA, name) for name in dict.fromkeys(payload.filenames)
        ]
        for path in paths:
            path.unlink()
        return {"deleted": len(paths)}

    @app.post("/api/gem/loras/rename")
    @state.idle_files
    def rename_gem_lora(payload: Rename):
        src = checked(loras, LORA, payload.old_name)
        raw = payload.new_name.strip()
        if not raw.lower().endswith(".safetensors"):
            raw = raw + ".safetensors"
        if (
            not raw
            or raw.startswith(".")
            or Path(raw).name != raw
            or not LORA.fullmatch(raw)
        ):
            raise HTTPException(422, "文件名无效，请使用合法的 .safetensors 名称")
        dst = loras / raw
        if dst != src:
            if dst.exists() or dst.is_symlink():
                raise HTTPException(409, "文件已存在")
            src.rename(dst)
        return {"name": dst.name}

    @app.post("/api/gem/images/batch_delete")
    @state.idle_files
    def remove(payload: Selection):
        directory = output()
        paths = [
            checked(directory, VALID, name) for name in dict.fromkeys(payload.filenames)
        ]
        for path in paths:
            path.unlink()
        return {"deleted": len(paths)}

    @app.post("/api/gem/images/rename")
    @state.idle_files
    def rename(payload: Rename):
        src = checked(output(), VALID, payload.old_name)
        stem = re.sub(r"\.png$", "", payload.new_name.strip(), flags=re.IGNORECASE)
        if not re.fullmatch(r"[\w -]{1,60}", stem) or "--" in stem:
            raise HTTPException(
                422, "名称限 1 到 60 个汉字、字母、数字、空格、下划线或单个短横线"
            )
        dst = src.with_name(stem + "--" + src.name.split("--")[-1])
        if dst != src:
            if dst.exists() or dst.is_symlink():
                raise HTTPException(409, "文件已存在")
            src.rename(dst)
        return {"name": dst.name}

    @app.post("/api/gem/images/zip")
    def archive(payload: Selection):
        directory = output()
        stream = tempfile.TemporaryFile()  # noqa: SIM115
        try:
            with state.files_lock, zipfile.ZipFile(stream, "w") as archive:
                for name in dict.fromkeys(payload.filenames):
                    archive.write(checked(directory, VALID, name), name)
            size = stream.tell()
            stream.seek(0)
            return StreamingResponse(
                iter(lambda: stream.read(1024**2), b""),
                media_type="application/zip",
                headers={
                    "Content-Length": str(size),
                    "Content-Disposition": 'attachment; filename="Anima-Gem.zip"',
                },
                background=BackgroundTask(stream.close),
            )
        except Exception:
            stream.close()
            raise

    @app.post("/api/gem/upload")
    def upload(payload: Upload):
        if not configured(root):
            raise HTTPException(409, "请先安装 Anima-Gem")
        try:
            raw = base64.b64decode(payload.data, validate=True)
            with Image.open(io.BytesIO(raw)) as im:
                if (
                    im.format not in {"JPEG", "PNG", "WEBP"}
                    or im.width * im.height > 16000000
                    or min(im.size) < 32
                ):
                    raise ValueError()
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                rgb.thumbnail((1800, 1800))
        except (binascii.Error, ValueError, OSError, Image.DecompressionBombError):
            raise HTTPException(422, "请上传有效的 JPG、PNG 或 WebP 图片") from None
        with state.files_lock, state.lock:
            if state.busy():
                raise HTTPException(409, "已有任务正在运行")
            folder = input_folder()
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            used = 0
            cutoff = time.time() - 86400
            for path in folder.glob("*.jpg"):
                if not INPUT.fullmatch(path.name) or path.is_symlink() or not path.is_file():
                    continue
                stat = path.stat()
                if stat.st_mtime < cutoff:
                    path.unlink(missing_ok=True)
                else:
                    used += stat.st_size
            content = io.BytesIO()
            rgb.save(content, format="JPEG", quality=95)
            if used + content.tell() > INPUT_QUOTA:
                raise HTTPException(413, "临时图片过多，请先清理")
            key = secrets.token_hex(16) + ".jpg"
            with (folder / key).open("xb") as stream:
                stream.write(content.getbuffer())
        return {"id": key}

    @app.post("/api/gem/stop")
    def stop():
        return state.stop("gem")

    def launch(mode, job):
        paths = []
        with state.files_lock, state.lock:
            if state.busy() or state.download_status["state"] == "running":
                raise HTTPException(409, "已有任务正在运行，请等待它结束")
            try:
                if mode != "install":
                    info = configured(root)
                    if not info:
                        raise HTTPException(409, "请先安装 Anima-Gem")
                    job.update(mode=mode, runtime=info, lora_dir=str(loras))
                    if job.get("lora"):
                        checked(loras, LORA, job["lora"])

                    def use(key):
                        p = checked(input_folder(), INPUT, key)
                        paths.append(p)
                        return str(p)

                    if mode == "train":
                        job["images"] = [use(key) for key in job["images"]]
                    else:
                        for field in ("reference", "reference_2"):
                            if job.get(field):
                                job[field] = use(job[field])
            except Exception:
                for path in paths:
                    path.unlink(missing_ok=True)
                raise
            current = state.gem_status = {
                "state": "running",
                "mode": mode,
                "message": "正在启动",
                "seed": job.get("seed"),
                "progress": 0,
            }
            state.gem_proc = None

        def worker():
            result = None
            error = ""
            proc = None
            try:
                with tempfile.NamedTemporaryFile("w", encoding="utf-8") as file:
                    json.dump(job, file)
                    file.flush()
                    if mode == "install":
                        cmd = [
                            sys.executable,
                            "-u",
                            str(HERE / "gem_setup.py"),
                            str(root),
                        ]
                    else:
                        cmd = [
                            info["python"],
                            "-u",
                            str(HERE / "gem_worker.py"),
                            file.name,
                        ]
                    proc = state.launch("gem", cmd, os.environ.copy())
                    if proc is None:
                        return
                    with proc:
                        for line in proc.stdout:
                            with state.lock:
                                if current["state"] != "running":
                                    continue
                                if mode == "install" and line.startswith(
                                    "GEM_TRANSFER:"
                                ):
                                    stats = json.loads(line.partition(":")[2])
                                    current.update(
                                        progress=stats["progress"],
                                        message=stats["message"],
                                    )
                                elif line.startswith("GEM:"):
                                    current["message"] = line[4:].strip()
                                    if mode == "install":
                                        current["progress"] = 0
                                elif line.startswith("FAIL:"):
                                    error = line[5:].strip()
                                elif line.startswith(("PNG:", "LORA:")):
                                    result = line.split(":", 1)[1].strip()
                                elif match := re.search(
                                    r"(\d+)%\|.*?\|\s*(\d+)/(\d+)", line
                                ):
                                    text = "训练中" if mode == "train" else "绘制中"
                                    loss = re.search(r"loss=([\d.e+-]+)", line)
                                    suffix = f" · loss {loss[1]}" if loss else ""
                                    current.update(
                                        progress=int(match[1]),
                                        message=f"{text} · {match[2]} / {match[3]} 步"
                                        + suffix,
                                    )
                                elif "out of memory" in line.lower():
                                    error = (
                                        "显存不足，请降低分辨率或先结束其他 GPU 任务"
                                    )
                                elif mode == "install" or "Error:" in line:
                                    print(
                                        "[Anima-Gem]",
                                        line.strip()[:400],
                                        file=sys.stderr,
                                        flush=True,
                                    )
                    if proc.returncode:
                        raise RuntimeError("Anima worker failed")
                    if mode == "install" and not configured(root):
                        raise RuntimeError("No compatible runtime")
                    if mode == "gen":
                        checked(output(), VALID, result)
                    if mode == "train":
                        checked(loras, LORA, result)
                with state.lock:
                    if current["state"] == "running":
                        message = {
                            "train": "训练完成，可在出图页选用这份 LoRA",
                            "install": "安装完成，可以开始出图",
                            "gen": "出图完成",
                        }[mode]
                        current.update(state="done", progress=100, message=message)
                        if result:
                            current["trained" if mode == "train" else "image"] = result
            except (OSError, RuntimeError, HTTPException, ValueError, TypeError):
                traceback.print_exc()
                with state.lock:
                    if current["state"] == "running":
                        current.update(
                            state="error",
                            message=error
                            or "任务失败，请检查显卡、磁盘空间和工作台日志后重试",
                        )
            finally:
                with state.lock:
                    if state.gem_proc is proc:
                        state.gem_proc = None
                for p in paths:
                    p.unlink(missing_ok=True)

        state.run_worker("gem", worker)
        return {"ok": True}

    @app.post("/api/gem/install")
    def setup():
        return launch("install", {})

    @app.get("/api/gem/artists")
    def artists():
        """Bundled Anima @artist style tags for prompt autocomplete."""
        return {"artists": list(load_artists())}

    @app.post("/api/gem/start")
    def start(job: Job):
        job.prompt = normalize_artists(job.prompt)
        if job.size not in SIZES or not job.prompt.strip():
            raise HTTPException(422, "请填写提示词并选择画幅")
        if job.ref_engine == "snapref":
            if job.reference_2 and not job.reference:
                raise HTTPException(422, "请先上传第一张参考图，再添加第二张")
            if job.snap_two and job.snap_mode == "style":
                raise HTTPException(422, "双人模式不适用于仅画风参考，请改用「角色与画风」或「仅角色」")
            if job.snap_two and not (job.reference and job.reference_2):
                raise HTTPException(422, "双人模式需要上传两张角色参考图，每个角色一张")
        elif job.reference_2:
            raise HTTPException(422, "第二张参考图仅用于 SnapRef v3 模式")
        if job.seed < 0:
            job.seed = secrets.randbits(32)
        data = job.model_dump()
        data["artists"] = artist_tags(job.prompt)
        return launch("gen", data)

    @app.post("/api/gem/train")
    def train(job: Training):
        if not job.trigger.strip() or not re.fullmatch(r"[A-Za-z0-9_-]+", job.name):
            raise HTTPException(422, "请填写模型名和触发词")
        if job.captions and len(job.captions) != len(job.images):
            raise HTTPException(422, "图片和描述的数量不一致")
        if any(len(c) > 500 for c in job.captions):
            raise HTTPException(422, "单张图片描述最多 500 字")
        return launch(
            "train",
            dict(
                job.model_dump(),
                output=job.name + "-" + secrets.token_hex(6) + ".safetensors",
                seed=secrets.randbits(32),
            ),
        )
