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
    save_every_n_epochs: int = 0  # 0 = auto (max(1, epochs // 4))
    save_precision: str = "bf16"  # bf16 | fp16 | fp32
    save_state: bool = False
    resolution: int = 1024
    train_batch_size: int = 1
    enable_bucket: bool = True
    bucket_no_upscale: bool = True
    num_repeats: int = 0  # 0 = use preset default
    vram_mode: str = "auto"  # auto | quality | low_vram
    gradient_checkpointing: bool = True
    gradient_accumulation_steps: int = 1
    blocks_to_swap: int | None = None  # None = auto
    seed: int = 42
    learning_rate: str = ""  # "" = use preset default
    lr_scheduler: str = "constant"  # constant | cosine | cosine_with_restarts | linear | constant_with_warmup
    lr_warmup_steps: int = 0
    optimizer_type: str = "adamw8bit"  # adamw8bit | adamw | adafactor
    max_grad_norm: float = 1.0
    network_dim: int = 0  # 0 = use preset default
    network_alpha: int = 0  # 0 = use preset default
    timestep_sampling: str = "sigmoid"  # sigmoid | shift | krea2_shift | uniform
    sigmoid_scale: float = 1.0
    discrete_flow_shift: float = 0.0  # 0 = use preset default
    guidance_scale: float = 1.0
    use_turbo_dit: bool = False
    turbo_dit_cache: bool = False


class SaveConfigPayload(BaseModel):
    name: str
    config: dict[str, Any]


class BatchDeletePayload(BaseModel):
    filenames: list[str]


class RenameFilePayload(BaseModel):
    old_name: str
    new_name: str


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
        self.config_dir = self.repo_root / "config"
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.saved_configs_file = self.config_dir / "krea2_easy_configs.json"
        self.history_file = self.config_dir / "krea2_easy_history.json"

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

    def load_saved_configs(self) -> dict[str, dict[str, Any]]:
        if not self.saved_configs_file.is_file():
            return {}
        try:
            data = json.loads(self.saved_configs_file.read_text(encoding="utf-8", errors="replace"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def save_user_config(self, name: str, cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
        clean_name = self.sanitize_name(name)
        all_cfgs = self.load_saved_configs()
        all_cfgs[clean_name] = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": cfg,
        }
        self.saved_configs_file.write_text(json.dumps(all_cfgs, ensure_ascii=False, indent=2), encoding="utf-8")
        return all_cfgs

    def delete_user_config(self, name: str) -> dict[str, dict[str, Any]]:
        all_cfgs = self.load_saved_configs()
        all_cfgs.pop(name, None)
        all_cfgs.pop(self.sanitize_name(name), None)
        self.saved_configs_file.write_text(json.dumps(all_cfgs, ensure_ascii=False, indent=2), encoding="utf-8")
        return all_cfgs

    def load_history(self) -> list[dict[str, Any]]:
        if not self.history_file.is_file():
            return []
        try:
            data = json.loads(self.history_file.read_text(encoding="utf-8", errors="replace"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def append_history(self, entry: dict[str, Any]) -> None:
        hist = self.load_history()
        hist.insert(0, entry)
        hist = hist[:30]
        try:
            self.history_file.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def resolve_train_params(self, payload: TrainPayload) -> dict[str, Any]:
        preset = PRESETS.get(payload.preset, PRESETS["character"])
        models = self.check_models()
        hw = self.hardware_info()
        vram_mb = int(hw.get("vram_mb", 24576))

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

        if payload.blocks_to_swap is not None and payload.blocks_to_swap >= 0:
            blocks_to_swap = min(40, int(payload.blocks_to_swap))
        else:
            blocks_to_swap = 12 if use_fp8 else 0
            if vram_mb < 18000:
                blocks_to_swap = 20

        turbo_dit_path = ""
        if payload.use_turbo_dit:
            if use_fp8 and models["turbo_fp8"]["exists"]:
                turbo_dit_path = models["turbo_fp8"]["path"]
            elif models["turbo_bf16"]["exists"]:
                turbo_dit_path = models["turbo_bf16"]["path"]
            elif models["turbo_fp8"]["exists"]:
                turbo_dit_path = models["turbo_fp8"]["path"]

        epochs = max(1, min(200, int(payload.epochs)))
        save_every = int(payload.save_every_n_epochs) if payload.save_every_n_epochs > 0 else max(1, epochs // 4)
        save_every = max(1, min(epochs, save_every))
        save_precision = payload.save_precision if payload.save_precision in {"bf16", "fp16", "fp32"} else "bf16"
        res = max(512, min(1536, int(payload.resolution)))
        batch_size = max(1, min(8, int(payload.train_batch_size)))
        grad_accum = max(1, min(16, int(payload.gradient_accumulation_steps)))
        num_repeats = max(1, min(50, int(payload.num_repeats) if payload.num_repeats > 0 else int(preset["num_repeats"])))
        lr = (payload.learning_rate or "").strip() or str(preset["learning_rate"])
        lr_scheduler = payload.lr_scheduler if payload.lr_scheduler in {
            "constant", "cosine", "cosine_with_restarts", "linear", "constant_with_warmup"
        } else "constant"
        lr_warmup = max(0, min(5000, int(payload.lr_warmup_steps)))
        optimizer = payload.optimizer_type if payload.optimizer_type in {"adamw8bit", "adamw", "adafactor"} else "adamw8bit"
        max_grad_norm = max(0.0, min(10.0, float(payload.max_grad_norm)))
        net_dim = max(4, min(256, int(payload.network_dim) if payload.network_dim > 0 else int(preset["network_dim"])))
        net_alpha = max(1, min(256, int(payload.network_alpha) if payload.network_alpha > 0 else int(preset["network_alpha"])))
        ts = payload.timestep_sampling if payload.timestep_sampling in {
            "sigmoid", "shift", "krea2_shift", "uniform"
        } else "sigmoid"
        sigmoid_scale = max(0.1, min(10.0, float(payload.sigmoid_scale)))
        flow_shift = float(payload.discrete_flow_shift) if payload.discrete_flow_shift > 0 else float(preset["discrete_flow_shift"])
        guidance_scale = max(0.0, min(20.0, float(payload.guidance_scale)))
        seed = int(payload.seed)

        proj = self.sanitize_name(payload.project)
        proj_dir = self.datasets_root / proj
        img_dir = proj_dir / "img"
        cache_dir = proj_dir / "cache"

        toml_lines = [
            'model_train_type = "krea2-lora"',
            f'dit = {json.dumps(dit_path)}',
            f'vae = {json.dumps(models["vae"]["path"])}',
            f'text_encoder = {json.dumps(models["text_encoder"]["path"])}',
        ]
        if turbo_dit_path:
            toml_lines.append(f'turbo_dit = {json.dumps(turbo_dit_path)}')
            toml_lines.append(f'turbo_dit_cache = {"true" if payload.turbo_dit_cache else "false"}')
        toml_lines.extend([
            f'timestep_sampling = {json.dumps(ts)}',
            f'sigmoid_scale = {sigmoid_scale}',
            f'discrete_flow_shift = {flow_shift}',
            f'guidance_scale = {guidance_scale}',
            f'train_data_dir = {json.dumps(str(img_dir))}',
            f'resolution = "{res},{res}"',
            f'enable_bucket = {"true" if payload.enable_bucket else "false"}',
            f'bucket_no_upscale = {"true" if payload.bucket_no_upscale else "false"}',
            'caption_extension = ".txt"',
            f'num_repeats = {num_repeats}',
            f'output_name = {json.dumps(proj)}',
            f'output_dir = {json.dumps(str(self.output_dir))}',
            f'save_precision = {json.dumps(save_precision)}',
            f'save_every_n_epochs = {save_every}',
            f'save_state = {"true" if payload.save_state else "false"}',
            f'max_train_epochs = {epochs}',
            f'train_batch_size = {batch_size}',
            f'gradient_checkpointing = {"true" if payload.gradient_checkpointing else "false"}',
            f'gradient_accumulation_steps = {grad_accum}',
            f'seed = {seed}',
            f'learning_rate = {lr}',
            f'lr_scheduler = {json.dumps(lr_scheduler)}',
            f'lr_warmup_steps = {lr_warmup}',
            f'optimizer_type = {json.dumps(optimizer)}',
            f'max_grad_norm = {max_grad_norm}',
            f'network_dim = {net_dim}',
            f'network_alpha = {net_alpha}',
            f'fp8_mode = {"true" if (use_fp8 or "fp8" in Path(dit_path).name.lower()) else "false"}',
            f'blocks_to_swap = {blocks_to_swap}',
        ])

        return {
            "proj": proj,
            "preset": preset,
            "models": models,
            "hw": hw,
            "vram_mb": vram_mb,
            "use_fp8": use_fp8,
            "dit_path": dit_path,
            "turbo_dit_path": turbo_dit_path,
            "turbo_dit_cache": bool(payload.turbo_dit_cache),
            "blocks_to_swap": blocks_to_swap,
            "epochs": epochs,
            "save_every": save_every,
            "save_precision": save_precision,
            "save_state": bool(payload.save_state),
            "res": res,
            "batch_size": batch_size,
            "enable_bucket": bool(payload.enable_bucket),
            "bucket_no_upscale": bool(payload.bucket_no_upscale),
            "num_repeats": num_repeats,
            "grad_ckpt": bool(payload.gradient_checkpointing),
            "grad_accum": grad_accum,
            "seed": seed,
            "lr": lr,
            "lr_scheduler": lr_scheduler,
            "lr_warmup": lr_warmup,
            "optimizer": optimizer,
            "max_grad_norm": max_grad_norm,
            "net_dim": net_dim,
            "net_alpha": net_alpha,
            "ts": ts,
            "sigmoid_scale": sigmoid_scale,
            "flow_shift": flow_shift,
            "guidance_scale": guidance_scale,
            "proj_dir": proj_dir,
            "img_dir": img_dir,
            "cache_dir": cache_dir,
            "toml_preview": "\n".join(toml_lines),
        }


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
            "saved_configs": state.load_saved_configs(),
            "history": state.load_history(),
        })

    @app.post("/api/configs/save")
    def save_config(payload: SaveConfigPayload) -> JSONResponse:
        if not (payload.name or "").strip():
            raise HTTPException(status_code=400, detail="请输入配置名称")
        cfgs = state.save_user_config(payload.name, payload.config)
        return JSONResponse({"ok": True, "saved_configs": cfgs})

    @app.delete("/api/configs/{name}")
    def delete_config(name: str) -> JSONResponse:
        cfgs = state.delete_user_config(name)
        return JSONResponse({"ok": True, "saved_configs": cfgs})

    @app.post("/api/validate_train")
    def validate_train(payload: TrainPayload) -> JSONResponse:
        plan = state.resolve_train_params(payload)
        models = plan["models"]
        images = state.list_images(plan["proj"])
        checks: list[dict[str, str]] = []
        has_error = False

        if models["ready"]:
            checks.append({"level": "ok", "title": "底模文件完整", "detail": f"DiT={Path(plan['dit_path']).name}，VAE、Qwen3-VL、分词器均已就绪"})
        else:
            has_error = True
            checks.append({"level": "error", "title": "缺少 Krea 2 必要底模", "detail": "请先在模型卡片点击【一键下载缺失模型】"})

        if len(images) >= 5:
            checks.append({"level": "ok", "title": f"训练图片充足（{len(images)} 张）", "detail": f"重复次数 {plan['num_repeats']}，总计 {len(images) * plan['num_repeats']} 步/轮"})
        elif len(images) >= 1:
            checks.append({"level": "warn", "title": f"训练图片偏少（仅 {len(images)} 张）", "detail": "可以训练，但建议准备 10~30 张清晰无水印图片效果更稳"})
        else:
            has_error = True
            checks.append({"level": "error", "title": "尚未上传训练图片", "detail": "请先在「数据集」上传至少 1 张训练图片"})

        empty_caps = sum(1 for im in images if not im.get("caption"))
        if images and empty_caps == 0:
            checks.append({"level": "ok", "title": "图片描述 (Caption) 完整", "detail": "所有训练图片都已写入触发词/描述"})
        elif images:
            checks.append({"level": "warn", "title": f"有 {empty_caps} 张图片未填描述", "detail": "建议点一下「批量打标」，把触发词自动写入每张图"})

        vram_gb = round(plan["vram_mb"] / 1024)
        if not plan["use_fp8"] and plan["vram_mb"] < 30000:
            checks.append({"level": "warn", "title": f"显存可能吃紧（当前 {vram_gb}GB）", "detail": "建议将显存策略改为「自动适配」或「省显存 FP8」，避免爆显存"})
        else:
            checks.append({"level": "ok", "title": f"显存策略合理（{vram_gb}GB 显存）", "detail": f"FP8={plan['use_fp8']}，Swap={plan['blocks_to_swap']}，分辨率={plan['res']}×{plan['res']}"})

        if payload.use_turbo_dit and not plan["turbo_dit_path"]:
            checks.append({"level": "warn", "title": "未检测到 Turbo 底模", "detail": "已勾选 Turbo 采样底模但本地未下载，训练时将自动忽略该项"})

        if not state.musubi_python.is_file():
            has_error = True
            checks.append({"level": "error", "title": "未找到 Musubi 训练环境", "detail": str(state.musubi_python)})

        return JSONResponse({
            "ok": not has_error,
            "checks": checks,
            "toml_preview": plan["toml_preview"],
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
            plan = state.resolve_train_params(payload)
            models = plan["models"]
            if not models["ready"]:
                raise HTTPException(status_code=400, detail="Krea 2 模型尚未下载完整，请先点击【一键下载缺失模型】")

            proj = plan["proj"]
            images = state.list_images(proj)
            if len(images) < 1:
                raise HTTPException(status_code=400, detail="请先在「数据集」上传至少 1 张训练图片（建议 10~30 张）")

            if not state.musubi_python.is_file():
                raise HTTPException(status_code=500, detail=f"未找到 Musubi 训练环境: {state.musubi_python}")

            preset = plan["preset"]
            use_fp8 = plan["use_fp8"]
            dit_path = plan["dit_path"]
            blocks_to_swap = plan["blocks_to_swap"]
            proj_dir = plan["proj_dir"]
            img_dir = plan["img_dir"]
            cache_dir = plan["cache_dir"]
            cache_dir.mkdir(parents=True, exist_ok=True)
            dataset_toml = proj_dir / "dataset.toml"

            res = plan["res"]
            dataset_toml.write_text(
                f"""[general]
resolution = [{res}, {res}]
caption_extension = ".txt"
batch_size = {plan["batch_size"]}
enable_bucket = {"true" if plan["enable_bucket"] else "false"}
bucket_no_upscale = {"true" if plan["bucket_no_upscale"] else "false"}

[[datasets]]
image_directory = {json.dumps(str(img_dir))}
cache_directory = {json.dumps(str(cache_dir))}
num_repeats = {plan["num_repeats"]}
""",
                encoding="utf-8",
            )

            epochs = plan["epochs"]
            py = str(state.musubi_python)
            accelerate_bin = str(state.musubi_python.parent / "accelerate")
            vae_path = models["vae"]["path"]
            te_path = models["text_encoder"]["path"]
            src_dir = state.musubi_dir / "src" / "musubi_tuner"

            train_cmd = [
                accelerate_bin, "launch", "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16",
                str(src_dir / "krea2_train_network.py"),
                "--dit", dit_path,
                "--vae", vae_path,
                "--dataset_config", str(dataset_toml),
                "--sdpa",
                "--mixed_precision", "bf16",
                "--save_precision", plan["save_precision"],
                "--timestep_sampling", plan["ts"],
                "--sigmoid_scale", str(plan["sigmoid_scale"]),
                "--weighting_scheme", "none",
                "--discrete_flow_shift", str(plan["flow_shift"]),
                "--guidance_scale", str(plan["guidance_scale"]),
                "--optimizer_type", plan["optimizer"],
                "--learning_rate", str(plan["lr"]),
                "--lr_scheduler", plan["lr_scheduler"],
                "--lr_warmup_steps", str(plan["lr_warmup"]),
                "--max_grad_norm", str(plan["max_grad_norm"]),
                "--gradient_accumulation_steps", str(plan["grad_accum"]),
                "--seed", str(plan["seed"]),
                "--network_module", "musubi_tuner.networks.lora_krea2",
                "--network_dim", str(plan["net_dim"]),
                "--network_alpha", str(plan["net_alpha"]),
                "--max_train_epochs", str(epochs),
                "--save_every_n_epochs", str(plan["save_every"]),
                "--output_dir", str(state.output_dir),
                "--output_name", proj,
            ]
            if plan["grad_ckpt"]:
                train_cmd.append("--gradient_checkpointing")
            if plan["save_state"]:
                train_cmd.append("--save_state")
            if use_fp8 or "fp8" in Path(dit_path).name.lower():
                train_cmd.extend(["--fp8_base", "--fp8_scaled"])
            if blocks_to_swap > 0:
                train_cmd.extend(["--blocks_to_swap", str(blocks_to_swap)])
            if plan["turbo_dit_path"]:
                train_cmd.extend(["--turbo_dit", plan["turbo_dit_path"]])
                if plan["turbo_dit_cache"]:
                    train_cmd.append("--turbo_dit_cache")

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
                    train_cmd,
                ),
            ]
            state.append_history({
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "project": proj,
                "preset": preset["label"],
                "epochs": epochs,
                "resolution": res,
                "lr": plan["lr"],
                "network_dim": plan["net_dim"],
                "network_alpha": plan["net_alpha"],
                "config": payload.model_dump(),
            })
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

    @app.delete("/api/outputs/{filename}")
    def delete_output_lora(filename: str) -> JSONResponse:
        target = safe_child_path(state.output_dir, filename)
        if target.is_file():
            target.unlink()
        return JSONResponse({"ok": True, "deleted": 1})

    @app.post("/api/outputs/batch_delete")
    def batch_delete_output_loras(payload: BatchDeletePayload) -> JSONResponse:
        deleted = 0
        for name in payload.filenames:
            try:
                target = safe_child_path(state.output_dir, name)
            except HTTPException:
                continue
            if target.is_file():
                target.unlink()
                deleted += 1
        return JSONResponse({"ok": True, "deleted": deleted})

    @app.post("/api/outputs/rename")
    def rename_output_lora(payload: RenameFilePayload) -> JSONResponse:
        src = safe_child_path(state.output_dir, payload.old_name)
        if not src.is_file():
            raise HTTPException(status_code=404, detail="原文件不存在")
        raw_new = safe_filename(payload.new_name, fallback="")
        if not raw_new:
            raise HTTPException(status_code=400, detail="新文件名不能为空")
        if not raw_new.lower().endswith(".safetensors"):
            raw_new = f"{raw_new}.safetensors"
        dst = safe_child_path(state.output_dir, raw_new)
        if dst == src:
            return JSONResponse({"ok": True, "name": dst.name})
        if dst.exists():
            raise HTTPException(status_code=400, detail=f"已存在同名文件：{dst.name}")
        src.rename(dst)
        return JSONResponse({"ok": True, "name": dst.name})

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
            num_images = max(1, min(20, int(payload.num_images)))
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

    @app.delete("/api/gen_images/{filename}")
    def delete_gen_image(filename: str) -> JSONResponse:
        target = safe_child_path(state.gen_output_dir, filename)
        if target.is_file():
            target.unlink()
        return JSONResponse({"ok": True, "deleted": 1})

    @app.post("/api/gen_images/batch_delete")
    def batch_delete_gen_images(payload: BatchDeletePayload) -> JSONResponse:
        deleted = 0
        for name in payload.filenames:
            try:
                target = safe_child_path(state.gen_output_dir, name)
            except HTTPException:
                continue
            if target.is_file():
                target.unlink()
                deleted += 1
        return JSONResponse({"ok": True, "deleted": deleted})

    @app.post("/api/gen_images/rename")
    def rename_gen_image(payload: RenameFilePayload) -> JSONResponse:
        src = safe_child_path(state.gen_output_dir, payload.old_name)
        if not src.is_file():
            raise HTTPException(status_code=404, detail="原图片不存在")
        raw_new = safe_filename(payload.new_name, fallback="")
        if not raw_new:
            raise HTTPException(status_code=400, detail="新文件名不能为空")
        orig_ext = src.suffix.lower() or ".png"
        if Path(raw_new).suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
            raw_new = f"{raw_new}{orig_ext}"
        dst = safe_child_path(state.gen_output_dir, raw_new)
        if dst == src:
            return JSONResponse({"ok": True, "name": dst.name})
        if dst.exists():
            raise HTTPException(status_code=400, detail=f"已存在同名图片：{dst.name}")
        src.rename(dst)
        return JSONResponse({"ok": True, "name": dst.name})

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
