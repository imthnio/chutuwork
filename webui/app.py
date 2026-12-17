#!/usr/bin/env python3
"""Krea 2 LoRA 小白一键训练 WebUI 后端服务 (FastAPI, 零额外构建依赖)."""

from __future__ import annotations

import argparse
import atexit
import base64
import binascii
import json
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel
import uvicorn


UI_DIR = Path(__file__).resolve().parent
ALLOWED_IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_SINGLE_IMG_BYTES = 30 * 1024 * 1024  # 30 MB

# 预设训练方案（为小白调好最佳参数）
PRESETS: dict[str, dict[str, Any]] = {
    "character": {
        "label": "人物 / 角色",
        "learning_rate": "1e-4",
        "network_dim": 32,
        "network_alpha": 32,
        "default_epochs": 14,
        "num_repeats": 2,
        "discrete_flow_shift": 2.5,
    },
    "style": {
        "label": "画风 / 艺术风格",
        "learning_rate": "8e-5",
        "network_dim": 32,
        "network_alpha": 16,
        "default_epochs": 16,
        "num_repeats": 2,
        "discrete_flow_shift": 3.0,
    },
    "object": {
        "label": "产品 / 物体 / 服装",
        "learning_rate": "1e-4",
        "network_dim": 24,
        "network_alpha": 24,
        "default_epochs": 12,
        "num_repeats": 2,
        "discrete_flow_shift": 2.5,
    },
}


def safe_filename(raw_name: str, fallback: str = "file") -> str:
    """清洗跨平台文件名，彻底防止路径穿越与特殊控制字符."""
    normalized = (raw_name or "").replace("\\", "/").split("/")[-1].strip()
    normalized = re.sub(r"[\x00-\x1f<>:\"|?*]+", "_", normalized)
    normalized = normalized.lstrip(".")
    return normalized or fallback


def safe_child_path(base_dir: Path, raw_name: str) -> Path:
    """确保目标路径严格位于 base_dir 之内."""
    name = safe_filename(raw_name, fallback="")
    if not name:
        raise HTTPException(status_code=400, detail="非法文件名")
    base_resolved = base_dir.resolve()
    target = (base_resolved / name).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="非法文件路径") from exc
    return target


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if not proc or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass


class UploadPayload(BaseModel):
    project: str = "my_krea2_lora"
    trigger_word: str = ""
    files: list[dict[str, str]]  # [{"name": "1.png", "data_url": "data:image/png;base64,..."}]


class CaptionBatchPayload(BaseModel):
    project: str = "my_krea2_lora"
    trigger_word: str = ""
    default_caption: str = ""
    overwrite: bool = False


class SingleCaptionPayload(BaseModel):
    project: str
    filename: str
    caption: str


class DownloadModelsPayload(BaseModel):
    variant: str = "auto"  # auto | bf16 | fp8 | both
    include_turbo: bool = False


class TrainPayload(BaseModel):
    project: str = "my_krea2_lora"
    preset: str = "character"
    trigger_word: str = ""
    epochs: int = 14
    resolution: int = 1024
    vram_mode: str = "auto"  # auto | quality | low_vram


class GeneratePayload(BaseModel):
    prompt: str
    negative_prompt: str = ""
    lora_id: str = ""  # "" or "output:name.safetensors" or "uploaded:name.safetensors"
    lora_strength: float = 0.85
    aspect: str = "1024x1024"
    num_images: int = 1
    seed: int | None = None
    steps: int = 0  # 0 = auto (8 for turbo, 24 for raw)
    dit_mode: str = "auto"  # auto | turbo | raw


class AppState:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self.models_dir = self.repo_root / "sd-models" / "krea2"
        self.datasets_root = self.repo_root / "data" / "krea2_easy"
        self.output_dir = self.repo_root / "output"
        self.custom_loras_dir = self.repo_root / "loras_uploaded"
        self.gen_output_dir = self.repo_root / "output_images"
        self.musubi_dir = self.repo_root / "extensions" / "musubi_tuner"
        self.musubi_python = Path(
            os.environ.get("MUSUBI_PYTHON")
            or (self.musubi_dir / ".venv" / "bin" / "python")
        )
        self.datasets_root.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.custom_loras_dir.mkdir(parents=True, exist_ok=True)
        self.gen_output_dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.Lock()
        self.train_proc: subprocess.Popen | None = None
        self.download_proc: subprocess.Popen | None = None
        self.gen_proc: subprocess.Popen | None = None

        self.gen_status: dict[str, Any] = {
            "state": "idle",  # idle | running | done | error | stopped
            "message": "等待开始出图",
            "logs": [],
        }

        self.train_status: dict[str, Any] = {
            "state": "idle",  # idle | running | done | error | stopped
            "stage": "",
            "stage_index": 0,
            "stage_total": 3,
            "progress": 0,
            "epoch": 0,
            "total_epochs": 0,
            "loss": None,
            "message": "等待开始训练",
            "logs": [],
        }
        self.download_status: dict[str, Any] = {
            "state": "idle",  # idle | running | done | error
            "message": "",
            "logs": [],
        }

    def cleanup_all(self) -> None:
        with self.lock:
            procs = [self.train_proc, self.gen_proc, self.download_proc]
        for proc in procs:
            _terminate_proc(proc)

    def ui_version(self) -> str:
        ver_file = UI_DIR / "VERSION"
        if ver_file.is_file():
            try:
                txt = ver_file.read_text(encoding="utf-8", errors="replace").strip()
                if txt:
                    return txt
            except Exception:
                pass
        return "dev"

    def pro_port(self) -> int:
        raw = os.environ.get("PRO_UI_PORT") or os.environ.get("MIKAZUKI_PORT") or "6007"
        try:
            port = int(raw)
            return port if 1 <= port <= 65535 else 6007
        except ValueError:
            return 6007

    def hardware_info(self) -> dict[str, Any]:
        hw_file = self.repo_root / "config" / "krea2_hardware.json"
        if hw_file.is_file():
            try:
                data = json.loads(hw_file.read_text(encoding="utf-8", errors="replace"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        # 实时回退检测
        gpu_name, vram_mb = "NVIDIA GPU", 24576
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            gpu_name = parts[0]
            vram_mb = int(float(parts[1]))
        except Exception:
            pass
        vram_gb = round(vram_mb / 1024)
        return {
            "gpu_name": gpu_name,
            "vram_mb": vram_mb,
            "vram_gb": vram_gb,
            "recommended_precision": "bf16" if vram_mb >= 30000 else "fp8",
            "recommended_fp8": vram_mb < 30000,
            "recommended_blocks_to_swap": 0 if vram_mb >= 30000 else 12,
        }

    def check_models(self) -> dict[str, Any]:
        d = self.models_dir
        bf16 = d / "krea2_raw_bf16.safetensors"
        fp8 = d / "krea2_raw_fp8_scaled.safetensors"
        turbo_bf16 = d / "krea2_turbo_bf16.safetensors"
        turbo_fp8 = d / "krea2_turbo_fp8_scaled.safetensors"
        te = d / "qwen3_vl_4b.safetensors"
        vae = d / "qwen_image_vae.safetensors"
        tok_dir = d / "qwen3-vl-tokenizer"
        tok_ok = (tok_dir / "tokenizer.json").is_file() and (tok_dir / "tokenizer_config.json").is_file()

        def file_info(p: Path, min_mb: int = 1) -> dict[str, Any]:
            downloading = (p.parent / f"{p.name}.aria2").is_file()
            is_complete = p.is_file() and not downloading and p.stat().st_size >= min_mb * 1024 * 1024
            size_gb = round(p.stat().st_size / (1024**3), 2) if p.is_file() else 0.0
            return {"exists": is_complete, "downloading": downloading, "size_gb": size_gb, "path": str(p)}

        dit_bf16 = file_info(bf16, 1000)
        dit_fp8 = file_info(fp8, 1000)
        te_info = file_info(te, 500)
        vae_info = file_info(vae, 50)
        ready = (dit_bf16["exists"] or dit_fp8["exists"]) and te_info["exists"] and vae_info["exists"] and tok_ok
        return {
            "ready": ready,
            "models_dir": str(d),
            "dit_bf16": dit_bf16,
            "dit_fp8": dit_fp8,
            "turbo_bf16": file_info(turbo_bf16, 1000),
            "turbo_fp8": file_info(turbo_fp8, 1000),
            "text_encoder": te_info,
            "vae": vae_info,
            "tokenizer_ready": tok_ok,
        }

    def sanitize_name(self, name: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", (name or "").strip()).strip("_")
        return cleaned[:64] or "my_krea2_lora"

    def project_img_dir(self, project: str) -> Path:
        p = self.datasets_root / self.sanitize_name(project) / "img"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def list_images(self, project: str) -> list[dict[str, str]]:
        img_dir = self.project_img_dir(project)
        safe_proj = self.sanitize_name(project)
        items = []
        for f in sorted(img_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in ALLOWED_IMG_EXTS:
                txt = f.with_suffix(".txt")
                caption = ""
                if txt.is_file():
                    try:
                        caption = txt.read_text(encoding="utf-8", errors="replace").strip()
                    except Exception:
                        caption = ""
                items.append({
                    "name": f.name,
                    "caption": caption,
                    "url": f"/api/images/{safe_proj}/{f.name}",
                })
        return items

    def list_outputs(self) -> list[dict[str, Any]]:
        results = []
        if not self.output_dir.is_dir():
            return results
        for f in sorted(self.output_dir.glob("*.safetensors"), key=lambda x: x.stat().st_mtime, reverse=True):
            st = f.stat()
            results.append({
                "name": f.name,
                "size_mb": round(st.st_size / (1024 * 1024), 1),
                "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            })
        return results

    def list_all_loras(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for source, folder, tag in (
            ("output", self.output_dir, "自训"),
            ("uploaded", self.custom_loras_dir, "已上传"),
        ):
            if not folder.is_dir():
                continue
            for f in sorted(folder.glob("*.safetensors"), key=lambda x: x.stat().st_mtime, reverse=True):
                items.append({
                    "id": f"{source}:{f.name}",
                    "source": source,
                    "tag": tag,
                    "name": f.name,
                    "size_mb": round(f.stat().st_size / (1024 * 1024), 1),
                    "path": str(f),
                })
        return items

    def resolve_lora_path(self, lora_id: str) -> Path | None:
        if not lora_id or ":" not in lora_id:
            return None
        source, name = lora_id.split(":", 1)
        if source == "output":
            base = self.output_dir
        elif source == "uploaded":
            base = self.custom_loras_dir
        else:
            return None
        try:
            p = safe_child_path(base, name)
        except HTTPException:
            return None
        return p if p.is_file() else None

    def list_gen_images(self) -> list[dict[str, Any]]:
        imgs = []
        if not self.gen_output_dir.is_dir():
            return imgs
        files = [
            f for f in self.gen_output_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        ]
        for f in sorted(files, key=lambda x: x.stat().st_mtime, reverse=True)[:40]:
            imgs.append({
                "name": f.name,
                "url": f"/api/gen_images/{f.name}",
                "download_url": f"/api/download_gen_image/{f.name}",
                "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.stat().st_mtime)),
            })
        return imgs


def create_app(repo_root: Path) -> FastAPI:
    state = AppState(repo_root)
    atexit.register(state.cleanup_all)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        state.cleanup_all()

    app = FastAPI(title="Krea 2 LoRA 小白训练助手", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = UI_DIR / "index.html"
        return HTMLResponse(
            html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/api/status")
    def get_status(project: str = "my_krea2_lora") -> JSONResponse:
        with state.lock:
            train = dict(state.train_status)
            train["logs"] = list(state.train_status["logs"][-80:])
            dl = dict(state.download_status)
            dl["logs"] = list(state.download_status["logs"][-40:])
            gen = dict(state.gen_status)
            gen["logs"] = list(state.gen_status["logs"][-50:])
        return JSONResponse({
            "ui_version": state.ui_version(),
            "pro_port": state.pro_port(),
            "hardware": state.hardware_info(),
            "models": state.check_models(),
            "train": train,
            "download": dl,
            "generate": gen,
            "images": state.list_images(project),
            "outputs": state.list_outputs(),
            "loras": state.list_all_loras(),
            "gen_images": state.list_gen_images(),
            "presets": PRESETS,
        })

    @app.post("/api/download_models")
    def download_models(payload: DownloadModelsPayload) -> JSONResponse:
        variant = payload.variant if payload.variant in {"auto", "bf16", "fp8", "both"} else "auto"
        with state.lock:
            if state.download_status["state"] == "running" or (
                state.download_proc and state.download_proc.poll() is None
            ):
                return JSONResponse({"ok": True, "message": "模型正在下载中"})
            script = state.repo_root / "krea2_easy_scripts" / "download_models.sh"
            if not script.is_file():
                raise HTTPException(status_code=500, detail=f"找不到下载脚本: {script}")
            state.download_status = {
                "state": "running",
                "message": "正在启动 16 线程极速下载...",
                "logs": [],
            }

        def _worker() -> None:
            env = os.environ.copy()
            env["KREA2_MODELS_DIR"] = str(state.models_dir)
            cmd = ["bash", str(script), variant, "1" if payload.include_turbo else "0"]
            proc: subprocess.Popen | None = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    start_new_session=True,
                )
                with state.lock:
                    state.download_proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean = line.rstrip("\n")
                    if clean:
                        with state.lock:
                            state.download_status["logs"].append(clean)
                            state.download_status["logs"] = state.download_status["logs"][-200:]
                            state.download_status["message"] = clean
                rc = proc.wait()
                with state.lock:
                    state.download_status["state"] = "done" if rc == 0 else "error"
                    state.download_status["message"] = "模型下载完成！" if rc == 0 else f"下载异常退出 (code={rc})"
            except Exception as exc:
                with state.lock:
                    state.download_status["state"] = "error"
                    state.download_status["message"] = f"下载失败: {exc}"
            finally:
                if proc and proc.stdout:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                with state.lock:
                    if state.download_proc is proc:
                        state.download_proc = None

        threading.Thread(target=_worker, daemon=True).start()
        return JSONResponse({"ok": True})

    @app.post("/api/upload_images")
    def upload_images(payload: UploadPayload) -> JSONResponse:
        img_dir = state.project_img_dir(payload.project)
        saved = 0
        skipped = 0
        trigger = payload.trigger_word.strip()
        for idx, item in enumerate(payload.files):
            raw_name = safe_filename(item.get("name", f"image_{idx}.png"), fallback=f"image_{idx}.png")
            ext = Path(raw_name).suffix.lower()
            if ext not in ALLOWED_IMG_EXTS:
                skipped += 1
                continue
            data_url = item.get("data_url", "")
            if "," not in data_url:
                skipped += 1
                continue
            b64_part = data_url.split(",", 1)[1]
            try:
                img_bytes = base64.b64decode(b64_part, validate=False)
            except (binascii.Error, ValueError):
                skipped += 1
                continue
            if not img_bytes or len(img_bytes) > MAX_SINGLE_IMG_BYTES:
                skipped += 1
                continue
            target = safe_child_path(img_dir, raw_name)
            target.write_bytes(img_bytes)
            txt = target.with_suffix(".txt")
            if not txt.is_file():
                txt.write_text(trigger or "high quality photo", encoding="utf-8")
            saved += 1
        return JSONResponse({
            "ok": True,
            "saved": saved,
            "skipped": skipped,
            "images": state.list_images(payload.project),
        })

    @app.post("/api/captions/batch")
    def batch_captions(payload: CaptionBatchPayload) -> JSONResponse:
        img_dir = state.project_img_dir(payload.project)
        trigger = payload.trigger_word.strip()
        desc = payload.default_caption.strip()
        full_text = ", ".join(p for p in (trigger, desc) if p) or "high quality"
        updated = 0
        for f in sorted(img_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in ALLOWED_IMG_EXTS:
                txt = f.with_suffix(".txt")
                if payload.overwrite or not txt.is_file():
                    txt.write_text(full_text, encoding="utf-8")
                    updated += 1
                elif trigger:
                    old = txt.read_text(encoding="utf-8", errors="replace").strip()
                    if trigger not in old:
                        txt.write_text(f"{trigger}, {old}" if old else trigger, encoding="utf-8")
                        updated += 1
        return JSONResponse({"ok": True, "updated": updated, "images": state.list_images(payload.project)})

    @app.post("/api/captions/single")
    def single_caption(payload: SingleCaptionPayload) -> JSONResponse:
        img_dir = state.project_img_dir(payload.project)
        target = safe_child_path(img_dir, payload.filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在")
        target.with_suffix(".txt").write_text(payload.caption.strip(), encoding="utf-8")
        return JSONResponse({"ok": True})

    @app.get("/api/images/{project}/{filename}")
    def get_image(project: str, filename: str) -> FileResponse:
        target = safe_child_path(state.project_img_dir(project), filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在")
        return FileResponse(target)

    @app.delete("/api/images/{project}/{filename}")
    def delete_image(project: str, filename: str) -> JSONResponse:
        target = safe_child_path(state.project_img_dir(project), filename)
        if target.is_file():
            target.unlink()
        txt = target.with_suffix(".txt")
        if txt.is_file():
            txt.unlink()
        return JSONResponse({"ok": True})

    @app.post("/api/start_train")
    def start_train(payload: TrainPayload) -> JSONResponse:
        with state.lock:
            if state.train_status["state"] == "running" or (
                state.train_proc and state.train_proc.poll() is None
            ):
                raise HTTPException(status_code=400, detail="已有训练任务正在运行，请先停止")
            if state.gen_status["state"] == "running" or (
                state.gen_proc and state.gen_proc.poll() is None
            ):
                raise HTTPException(status_code=400, detail="当前正在出图，请等出图完成后再开始训练")
            # 原子占位，防止并发双击启动多个训练进程
            state.train_status["state"] = "running"

        try:
            models = state.check_models()
            if not models["ready"]:
                raise HTTPException(status_code=400, detail="Krea 2 模型尚未下载完整，请先点击上方【一键极速下载缺失模型】")

            proj = state.sanitize_name(payload.project)
            images = state.list_images(proj)
            if len(images) < 1:
                raise HTTPException(status_code=400, detail="请先在第 1 步上传至少 1 张训练图片（建议 10~30 张）")

            if not state.musubi_python.is_file():
                raise HTTPException(status_code=500, detail=f"未找到 Musubi 训练环境: {state.musubi_python}")

            preset = PRESETS.get(payload.preset, PRESETS["character"])
            hw = state.hardware_info()

            # 选择 DiT 与显存策略
            use_fp8 = (
                payload.vram_mode == "low_vram"
                or (payload.vram_mode == "auto" and bool(hw.get("recommended_fp8", True)))
            )
            if use_fp8 and models["dit_fp8"]["exists"]:
                dit_path = models["dit_fp8"]["path"]
            elif models["dit_bf16"]["exists"]:
                dit_path = models["dit_bf16"]["path"]
            else:
                dit_path = models["dit_fp8"]["path"]

            blocks_to_swap = 12 if use_fp8 else 0
            if int(hw.get("vram_mb", 24576)) < 18000:
                blocks_to_swap = 20

            proj_dir = state.datasets_root / proj
            img_dir = proj_dir / "img"
            cache_dir = proj_dir / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            dataset_toml = proj_dir / "dataset.toml"

            res = max(512, min(1536, int(payload.resolution)))
            dataset_toml.write_text(
                f"""[general]
resolution = [{res}, {res}]
caption_extension = ".txt"
batch_size = 1
enable_bucket = true
bucket_no_upscale = true

[[datasets]]
image_directory = {json.dumps(str(img_dir))}
cache_directory = {json.dumps(str(cache_dir))}
num_repeats = {preset["num_repeats"]}
""",
                encoding="utf-8",
            )

            epochs = max(1, min(100, int(payload.epochs)))
            py = str(state.musubi_python)
            accelerate_bin = str(state.musubi_python.parent / "accelerate")
            vae_path = models["vae"]["path"]
            te_path = models["text_encoder"]["path"]
            src_dir = state.musubi_dir / "src" / "musubi_tuner"

            stages = [
                (
                    "第 1/3 步：正在缓存图片特征 (VAE Latents)...",
                    [py, str(src_dir / "krea2_cache_latents.py"), "--dataset_config", str(dataset_toml), "--vae", vae_path],
                ),
                (
                    "第 2/3 步：正在缓存文本编码 (Qwen3-VL)...",
                    [py, str(src_dir / "krea2_cache_text_encoder_outputs.py"), "--dataset_config", str(dataset_toml), "--text_encoder", te_path, "--batch_size", "1"],
                ),
                (
                    "第 3/3 步：正在训练 Krea 2 LoRA...",
                    [
                        accelerate_bin, "launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16",
                        str(src_dir / "krea2_train_network.py"),
                        "--dit", dit_path,
                        "--vae", vae_path,
                        "--dataset_config", str(dataset_toml),
                        "--sdpa",
                        "--mixed_precision", "bf16",
                        "--timestep_sampling", "shift",
                        "--weighting_scheme", "none",
                        "--discrete_flow_shift", str(preset["discrete_flow_shift"]),
                        "--optimizer_type", "adamw8bit",
                        "--learning_rate", str(preset["learning_rate"]),
                        "--gradient_checkpointing",
                        "--network_module", "musubi_tuner.networks.lora_krea2",
                        "--network_dim", str(preset["network_dim"]),
                        "--network_alpha", str(preset["network_alpha"]),
                        "--max_train_epochs", str(epochs),
                        "--save_every_n_epochs", str(max(1, epochs // 4)),
                        "--output_dir", str(state.output_dir),
                        "--output_name", proj,
                        *(["--fp8_base", "--fp8_scaled"] if (use_fp8 or "fp8" in Path(dit_path).name.lower()) else []),
                        *(["--blocks_to_swap", str(blocks_to_swap)] if blocks_to_swap > 0 else []),
                    ],
                ),
            ]
        except Exception:
            with state.lock:
                state.train_status["state"] = "idle"
            raise

        with state.lock:
            state.train_status = {
                "state": "running",
                "stage": stages[0][0],
                "stage_index": 1,
                "stage_total": 3,
                "progress": 2,
                "epoch": 0,
                "total_epochs": epochs,
                "loss": None,
                "message": stages[0][0],
                "logs": [f"[开始] 项目={proj}, 预设={preset['label']}, 显存省流={use_fp8}, 轮数={epochs}"],
            }

        def _train_worker() -> None:
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONPATH"] = str(state.musubi_dir / "src")
            epoch_re = re.compile(r"epoch\s+(\d+)/(\d+)", re.IGNORECASE)
            loss_re = re.compile(r"(?:avr_loss|loss)[=:]\s*([0-9.]+)", re.IGNORECASE)

            try:
                for idx, (label, cmd) in enumerate(stages, start=1):
                    with state.lock:
                        if state.train_status["state"] == "stopped":
                            return
                        state.train_status["stage"] = label
                        state.train_status["stage_index"] = idx
                        state.train_status["message"] = label
                        state.train_status["logs"].append(f"=== {label} ===")

                    proc: subprocess.Popen | None = None
                    try:
                        proc = subprocess.Popen(
                            cmd,
                            cwd=str(state.musubi_dir),
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            env=env,
                            start_new_session=True,
                        )
                        with state.lock:
                            state.train_proc = proc

                        assert proc.stdout is not None
                        for line in proc.stdout:
                            clean = line.rstrip("\n")
                            if not clean:
                                continue
                            with state.lock:
                                state.train_status["logs"].append(clean)
                                state.train_status["logs"] = state.train_status["logs"][-300:]
                                m_ep = epoch_re.search(clean)
                                if m_ep:
                                    cur_ep = int(m_ep.group(1))
                                    tot_ep = int(m_ep.group(2))
                                    state.train_status["epoch"] = cur_ep
                                    state.train_status["total_epochs"] = tot_ep
                                    state.train_status["progress"] = min(99, int(20 + 80 * cur_ep / max(1, tot_ep)))
                                elif idx == 1:
                                    state.train_status["progress"] = max(state.train_status["progress"], 10)
                                elif idx == 2:
                                    state.train_status["progress"] = max(state.train_status["progress"], 18)

                                m_loss = loss_re.search(clean)
                                if m_loss:
                                    state.train_status["loss"] = m_loss.group(1)

                        rc = proc.wait()
                    finally:
                        if proc and proc.stdout:
                            try:
                                proc.stdout.close()
                            except Exception:
                                pass
                        with state.lock:
                            if state.train_proc is proc:
                                state.train_proc = None

                    with state.lock:
                        if state.train_status["state"] == "stopped":
                            return
                    if rc != 0:
                        with state.lock:
                            state.train_status["state"] = "error"
                            state.train_status["message"] = f"{label} 失败 (exit={rc})，请查看下方日志"
                        return

                with state.lock:
                    state.train_status["state"] = "done"
                    state.train_status["progress"] = 100
                    state.train_status["message"] = f"🎉 训练完成！请在下方下载 {proj}.safetensors"
            except Exception as exc:
                with state.lock:
                    state.train_status["state"] = "error"
                    state.train_status["message"] = f"训练异常: {exc}"

        threading.Thread(target=_train_worker, daemon=True).start()
        return JSONResponse({"ok": True})

    @app.post("/api/stop_train")
    def stop_train() -> JSONResponse:
        with state.lock:
            state.train_status["state"] = "stopped"
            state.train_status["message"] = "已手动停止训练"
            proc = state.train_proc
        _terminate_proc(proc)
        return JSONResponse({"ok": True})

    @app.get("/api/download_lora/{filename}")
    def download_lora(filename: str) -> FileResponse:
        target = safe_child_path(state.output_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="文件不存在")
        return FileResponse(target, filename=target.name, media_type="application/octet-stream")

    @app.post("/api/upload_lora")
    async def upload_lora(request: Request, filename: str = "custom_lora.safetensors") -> JSONResponse:
        safe_name = safe_filename(filename, fallback="custom_lora.safetensors")
        if not safe_name.lower().endswith(".safetensors") or safe_name.lower() == ".safetensors":
            raise HTTPException(status_code=400, detail="请上传有效的 .safetensors 格式 LoRA 文件")
        target = safe_child_path(state.custom_loras_dir, safe_name)
        tmp_path = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        written = 0
        try:
            with tmp_path.open("wb") as f:
                async for chunk in request.stream():
                    if chunk:
                        f.write(chunk)
                        written += len(chunk)
            if written < 1024:
                tmp_path.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail="上传的文件为空或已损坏")
            os.replace(tmp_path, target)
        except HTTPException:
            raise
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f"保存 LoRA 失败: {exc}") from exc
        return JSONResponse({"ok": True, "id": f"uploaded:{safe_name}", "size_mb": round(written / (1024 * 1024), 1)})

    @app.delete("/api/loras/{source}/{filename}")
    def delete_lora(source: str, filename: str) -> JSONResponse:
        if source != "uploaded":
            raise HTTPException(status_code=400, detail="仅支持删除手动上传的 LoRA")
        target = safe_child_path(state.custom_loras_dir, filename)
        if target.is_file():
            target.unlink()
        return JSONResponse({"ok": True})

    @app.post("/api/generate")
    def generate_images(payload: GeneratePayload) -> JSONResponse:
        prompt = (payload.prompt or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="请输入画面描述（提示词）")

        with state.lock:
            if state.gen_status["state"] == "running" or (
                state.gen_proc and state.gen_proc.poll() is None
            ):
                raise HTTPException(status_code=400, detail="正在出图中，请稍等片刻")
            if state.train_status["state"] == "running" or (
                state.train_proc and state.train_proc.poll() is None
            ):
                raise HTTPException(status_code=400, detail="当前正在训练 LoRA，请等训练完成后再出图")
            state.gen_status["state"] = "running"

        try:
            models = state.check_models()
            if not models["ready"]:
                raise HTTPException(status_code=400, detail="Krea 2 底模尚未下载完整，请先点击上方【一键极速下载缺失模型】")

            if not state.musubi_python.is_file():
                raise HTTPException(status_code=500, detail=f"未找到推理环境: {state.musubi_python}")

            # 选择 DiT (支持 Turbo 与 Raw，排除正在下载中的文件)
            hw = state.hardware_info()
            low_vram = int(hw.get("vram_mb", 24576)) < 30000
            turbo_bf16_ok = models["turbo_bf16"]["exists"]
            turbo_fp8_ok = models["turbo_fp8"]["exists"]

            is_turbo = False
            if payload.dit_mode in {"turbo", "auto"} and (turbo_bf16_ok or turbo_fp8_ok):
                dit_path = (
                    models["turbo_fp8"]["path"]
                    if (low_vram and turbo_fp8_ok) or not turbo_bf16_ok
                    else models["turbo_bf16"]["path"]
                )
                is_turbo = True
            else:
                dit_path = (
                    models["dit_fp8"]["path"]
                    if (low_vram and models["dit_fp8"]["exists"]) or not models["dit_bf16"]["exists"]
                    else models["dit_bf16"]["path"]
                )

            try:
                w_str, h_str = payload.aspect.lower().split("x", 1)
                width, height = int(w_str), int(h_str)
            except Exception:
                width, height = 1024, 1024
            width = max(256, min(2048, (width // 16) * 16))
            height = max(256, min(2048, (height // 16) * 16))

            steps = max(1, min(100, payload.steps)) if payload.steps > 0 else (8 if is_turbo else 24)
            guidance = 1.0 if is_turbo else 4.5
            num_images = max(1, min(4, int(payload.num_images)))
            lora_strength = max(-2.0, min(3.0, float(payload.lora_strength)))

            gen_script = state.musubi_dir / "src" / "musubi_tuner" / "krea2_generate_image.py"
            cmd = [
                str(state.musubi_python),
                str(gen_script),
                "--dit", dit_path,
                "--vae", models["vae"]["path"],
                "--text_encoder", models["text_encoder"]["path"],
                "--width", str(width),
                "--height", str(height),
                "--steps", str(steps),
                "--guidance_scale", str(guidance),
                "--num-images", str(num_images),
                "--save_path", str(state.gen_output_dir),
            ]
            if payload.negative_prompt.strip() and guidance > 1.0:
                cmd.extend(["--negative_prompt", payload.negative_prompt.strip()])
            if payload.seed is not None:
                cmd.extend(["--seed", str(payload.seed)])
            if low_vram or "fp8" in Path(dit_path).name.lower():
                cmd.append("--fp8_scaled")
            if low_vram:
                cmd.extend(["--blocks_to_swap", "12", "--text_encoder_cpu"])

            lora_path = state.resolve_lora_path(payload.lora_id)
            if lora_path:
                cmd.extend(["--lora_weight", str(lora_path), "--lora_multiplier", str(lora_strength)])
            cmd.extend(["--", prompt])
        except Exception:
            with state.lock:
                state.gen_status["state"] = "idle"
            raise

        with state.lock:
            state.gen_status = {
                "state": "running",
                "message": f"正在出图（{width}x{height}, {steps}步" + (f", LoRA={lora_path.name}" if lora_path else "") + "）...",
                "logs": [f"[出图] DiT={Path(dit_path).name}, 步数={steps}, CFG={guidance}"],
            }

        def _gen_worker() -> None:
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONPATH"] = str(state.musubi_dir / "src")
            proc: subprocess.Popen | None = None
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(state.musubi_dir),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    start_new_session=True,
                )
                with state.lock:
                    state.gen_proc = proc
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean = line.rstrip("\n")
                    if clean:
                        with state.lock:
                            state.gen_status["logs"].append(clean)
                            state.gen_status["logs"] = state.gen_status["logs"][-200:]
                rc = proc.wait()
                with state.lock:
                    if state.gen_status["state"] == "stopped":
                        return
                    if rc == 0:
                        state.gen_status["state"] = "done"
                        state.gen_status["message"] = "🎨 出图完成！点击下方图片可放大或下载"
                    else:
                        state.gen_status["state"] = "error"
                        state.gen_status["message"] = f"出图失败 (exit={rc})，请查看日志"
            except Exception as exc:
                with state.lock:
                    state.gen_status["state"] = "error"
                    state.gen_status["message"] = f"出图异常: {exc}"
            finally:
                if proc and proc.stdout:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
                with state.lock:
                    if state.gen_proc is proc:
                        state.gen_proc = None

        threading.Thread(target=_gen_worker, daemon=True).start()
        return JSONResponse({"ok": True})

    @app.post("/api/stop_generate")
    def stop_generate() -> JSONResponse:
        with state.lock:
            state.gen_status["state"] = "stopped"
            state.gen_status["message"] = "已停止出图"
            proc = state.gen_proc
        _terminate_proc(proc)
        return JSONResponse({"ok": True})

    @app.get("/api/gen_images/{filename}")
    def get_gen_image(filename: str) -> FileResponse:
        target = safe_child_path(state.gen_output_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在")
        return FileResponse(target)

    @app.get("/api/download_gen_image/{filename}")
    def download_gen_image(filename: str) -> FileResponse:
        target = safe_child_path(state.gen_output_dir, filename)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在")
        return FileResponse(target, filename=target.name, media_type="application/octet-stream")

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Krea 2 LoRA 小白 WebUI")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--repo-root", default="/root/lora-scripts-next")
    args = parser.parse_args()
    app = create_app(Path(args.repo_root))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
