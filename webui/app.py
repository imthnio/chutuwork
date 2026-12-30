"""Krea 2 LoRA 小白一键训练 WebUI 后端服务 (FastAPI, 零额外构建依赖)."""

from __future__ import annotations

import argparse
import asyncio
import atexit
import base64
import binascii
import hashlib
import json
import logging
import math
import os
import re
import signal
import socket
import subprocess
import tempfile
import threading
import time
import tomllib
import uuid
import zipfile
from contextlib import asynccontextmanager, suppress
from functools import wraps
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse

if TYPE_CHECKING or __package__:
    from .check_files import complete
    from .chunks import Manifest, Uploads, downloadable
    from .epoch_control import update_progress
    from .gallery import publish_image, read_prompt, remove_image, rename_image
    from .generation import (
        DEFAULT_KREA_ASPECT,
        DEFAULT_KREA_HIRES_SCALE,
        DEFAULT_KREA_RAW_CFG,
        DEFAULT_KREA_RAW_STEPS,
        DEFAULT_KREA_TURBO_CFG,
        DEFAULT_KREA_TURBO_STEPS,
        filter_caption,
        hires_target_size,
        reference_aspects,
        resolve_hires_schedule_params,
        trained_triggers,
        trigger_for,
        with_triggers,
    )
    from .privacy import clear_private, inventory
    from .prompt_optimizer import OptimizePayload, optimize_prompt
    from .prompts import PromptSettings, merge, tags
    from .resource_usage import GpuMonitor, cpu_capacity, disk_usage, memory_usage
    from .shared_models import public_roots
    from .transfers import ModelTransfer
else:
    from check_files import complete
    from chunks import Manifest, Uploads, downloadable
    from epoch_control import update_progress
    from gallery import publish_image, read_prompt, remove_image, rename_image
    from generation import (
        DEFAULT_KREA_ASPECT,
        DEFAULT_KREA_HIRES_SCALE,
        DEFAULT_KREA_RAW_CFG,
        DEFAULT_KREA_RAW_STEPS,
        DEFAULT_KREA_TURBO_CFG,
        DEFAULT_KREA_TURBO_STEPS,
        filter_caption,
        hires_target_size,
        reference_aspects,
        resolve_hires_schedule_params,
        trained_triggers,
        trigger_for,
        with_triggers,
    )
    from privacy import clear_private, inventory
    from prompt_optimizer import OptimizePayload, optimize_prompt
    from prompts import PromptSettings, merge, tags
    from resource_usage import GpuMonitor, cpu_capacity, disk_usage, memory_usage
    from shared_models import public_roots
    from transfers import ModelTransfer


logger = logging.getLogger(__name__)
UI_DIR = Path(__file__).resolve().parent
ALLOWED_IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
PUBLIC_ROOT = Path("/.autodl-model/data")
# Direct availability hint for known locations. Full discovery runs outside polling.
PUBLIC_MODELS = {
    "krea2_raw_bf16.safetensors": "Krea-2-Raw/raw.safetensors",
    "krea2_turbo_bf16.safetensors": "Krea-2-Turbo/turbo.safetensors",
    "qwen3_vl_4b.safetensors": "Krea-2-Raw/text_encoder/model.safetensors",
    "qwen_image_vae.safetensors": "Krea-2-Raw/vae/diffusion_pytorch_model.safetensors",
}
LORA_EXTS = {".safetensors"}
MAX_LORA_BYTES = 2 * 1024**3
MAX_SINGLE_IMG_BYTES = 30 * 1024 * 1024  # 30 MB

# Krea 2 Raw，单卡、batch 1。数值参考 Musubi Krea 2 文档、Krea 2 官方训练说明与社区画风 LoRA 经验：
# 角色越多越要降学习率、提 Rank；笔触/光影画风要提高容量与曝光步数，先把线条、上色、光影牢牢绑定到触发词。
# 步数目标仍只是起点，不是质量保证；建议固定种子对比中后期多个保存版本。
PRESETS = {
    "anime": {
        "label": "二次元人物单人", "learning_rate": "1e-4", "max_repeats": 4, "target_updates": 1200,
        "max_epochs": 16, "network_dim": 32, "network_alpha": 32,
    },
    "anime_duo": {
        "label": "二次元人物双人", "learning_rate": "9e-5", "max_repeats": 5, "target_updates": 1400,
        "max_epochs": 20, "network_dim": 48, "network_alpha": 48,
    },
    "anime_group": {
        "label": "二次元人物3人-10人", "learning_rate": "8e-5", "max_repeats": 5, "target_updates": 1600,
        "max_epochs": 20, "network_dim": 64, "network_alpha": 64,
    },
    "style": {
        "label": "笔触光影画风", "learning_rate": "1e-4", "max_repeats": 8, "target_updates": 1800,
        "max_epochs": 24, "network_dim": 64, "network_alpha": 64,
    },
}


def recommend_preset(key: str, count: int) -> dict[str, Any]:
    """按图片数分配重复次数与轮数，让不同规模的素材都达到预设的目标曝光步数。"""
    preset = PRESETS.get(key, PRESETS["anime"])
    cap, max_epochs, target = preset["max_repeats"], preset["max_epochs"], preset["target_updates"]
    repeats, epochs = cap, max_epochs
    if count > 0:
        repeats = min(cap, max(1, math.ceil(target / (count * max_epochs))))
        epochs = min(max_epochs, max(1, round(target / (count * repeats))))
    return {
        "label": preset["label"], "learning_rate": preset["learning_rate"],
        "network_dim": preset["network_dim"], "network_alpha": preset["network_alpha"],
        "default_epochs": epochs, "num_repeats": repeats, "save_every_n_epochs": max(1, epochs // 4),
        "estimated_updates": count * repeats * epochs,
        "target_updates": target, "discrete_flow_shift": 2.5, "timestep_sampling": "krea2_shift",
        "style_default": key == "style",
    }


def duplicate_images(folder: Path) -> list[str]:
    """Hash only size collisions during explicit preflight, never during polling."""
    groups: dict[int, list[Path]] = {}
    for path, stat in listed_files(folder, ALLOWED_IMG_EXTS):
        groups.setdefault(stat.st_size, []).append(path)
    duplicates = []
    for group in groups.values():
        if len(group) < 2:
            continue
        seen = {}
        for path in group:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").digest()
            if digest in seen:
                duplicates.append(f"{seen[digest]} 和 {path.name}")
            else:
                seen[digest] = path.name
    return duplicates


def model_storage(path: Path, ready: bool, minimum: int) -> str:
    """Distinguish mounted public weights from private files and other links."""
    try:
        if ready:
            resolved = path.resolve(strict=True)
            if resolved.is_relative_to(PUBLIC_ROOT):
                return "public"
            if path.is_symlink():
                for root in public_roots():
                    if resolved.is_relative_to(root) and (
                        re.search(r"public|shared?|commons?|公盘|共享", str(root), re.IGNORECASE) or
                        os.statvfs(resolved).f_flag & os.ST_RDONLY
                    ):
                        return "public"
                if resolved.parent != path.parent.resolve():
                    return "external"
            return "local"
        if path.is_symlink():
            return "broken_link"
        if path.exists():
            return "invalid"
        source = PUBLIC_MODELS.get(path.name)
        if source and not path.exists() and complete(PUBLIC_ROOT / "krea" / source, minimum):
            return "public_available"
        return "download"
    except (OSError, RuntimeError):
        return "unknown"


def safe_filename(raw_name: str, fallback: str = "file") -> str:
    """清洗跨平台文件名，彻底防止路径穿越与特殊控制字符."""
    normalized = (raw_name or "").replace("\\", "/").split("/")[-1].strip()
    normalized = re.sub(r"[\x00-\x1f<>:\"|?*]+", "_", normalized)
    normalized = normalized.lstrip(".")
    if len(normalized.encode("utf-8")) > 220:
        raise HTTPException(status_code=400, detail="文件名过长，请缩短后重试")
    return normalized or fallback


def safe_child_path(base_dir: Path, raw_name: str) -> Path:
    """确保目标路径严格位于 base_dir 之内."""
    if not raw_name or safe_filename(raw_name, fallback="") != raw_name:
        raise HTTPException(status_code=400, detail="非法文件名")
    target = base_dir / raw_name
    if target.is_symlink():
        raise HTTPException(status_code=400, detail="请直接选择原文件")
    return target


def existing_file(folder: Path, name: str, extensions: set[str]) -> Path:
    path = safe_child_path(folder, name)
    if path.suffix.lower() not in extensions or not path.is_file():
        raise HTTPException(status_code=404, detail="文件不存在或格式不支持")
    return path


def read_config(path: Path) -> Any:
    # JSONResponse rejects NaN, Infinity and overflowing exponents, even nested ones.
    def finite(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("配置包含非有限数值")
        return number

    return json.loads(path.read_bytes(), parse_float=finite, parse_constant=finite)


def atomic_write(path: Path, data: str | bytes) -> None:
    tmp = path.with_name(f".{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def valid_image(data: bytes, ext: str) -> bool:
    expected = {".png": "PNG", ".jpeg": "JPEG", ".jpg": "JPEG", ".webp": "WEBP", ".bmp": "BMP"}
    try:
        with Image.open(BytesIO(data), formats=[expected[ext]]) as image:
            if image.width * image.height > 40_000_000 or min(image.size) < 16:
                return False
            image.load()
        return True
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return False


def listed_files(folder: Path, extensions: set[str]) -> list[tuple[Path, os.stat_result]]:
    entries = []
    for file in folder.iterdir():
        if file.suffix.lower() not in extensions or file.is_symlink() or file.name.startswith("."):
            continue
        try:
            if file.is_file() and (extensions != LORA_EXTS or complete(file)):
                entries.append((file, file.stat()))
        except FileNotFoundError:
            continue
    return sorted(entries, key=lambda pair: pair[1].st_mtime_ns, reverse=True)


def _terminate_proc(proc: subprocess.Popen | None) -> None:
    if not proc or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        with suppress(OSError):
            proc.terminate()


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
    variant: Literal["auto", "bf16", "fp8", "both"] = "auto"
    include_turbo: bool = False


class TrainPayload(PromptSettings):
    project: str = "my_krea2_lora"
    preset: str = "anime"
    epochs: int = 0  # 0 = choose from the preset and image count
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
    timestep_sampling: str = "krea2_shift"  # sigmoid | shift | krea2_shift | uniform
    sigmoid_scale: float = 1.0
    discrete_flow_shift: float = 0.0  # 0 = use preset default
    guidance_scale: float = 1.0
    use_turbo_dit: bool = False
    turbo_dit_cache: bool = False

    def global_caption(self):
        """笔触光影画风只绑定画风触发词与可选锚点，不读取人物特征字段。"""
        if self.preset == "style":
            if not self.character_enabled:
                return ""
            fixed = tags(self.fixed_traits)
            if fixed and not self.trigger_word.strip():
                raise HTTPException(400, "设置要略去的画风词时，请先填写画风触发词")
            return merge(self.trigger_word, merge(self.manual_prompt, "", omit=fixed))
        return super().global_caption()

    def trait_description(self):
        if self.preset == "style":
            return self.manual_prompt.strip()
        return super().trait_description()


class SaveConfigPayload(BaseModel):
    name: str
    config: dict[str, Any]


class BatchDeletePayload(BaseModel):
    filenames: list[str]


class RenameFilePayload(BaseModel):
    old_name: str
    new_name: str


class ImageSelection(BatchDeletePayload):
    project: str


class Adapter(BaseModel):
    id: str
    trigger_word: str | None = None  # None 自动识别，空字符串保留用户手动清空的选择
    strength: float = Field(default=0.8, ge=0, le=2)


REFERENCE_ASPECTS = {
    "pose": "body poses and actions", "composition": "composition and framing",
    "angle": "camera angle", "expression": "facial expressions", "clothing": "clothes",
    "background": "background and environment", "style": "art style and rendering",
}


class Reference(BaseModel):
    image: str
    mode: str = "deep"
    aspects: list[str]
    strength: int = Field(50, ge=1, le=95)
    subject_priority: bool = True

    def decode(self):
        if self.mode not in ("normal", "deep") or not self.aspects or set(self.aspects) - REFERENCE_ASPECTS.keys():
            raise HTTPException(400, "请选择参考模式和至少一项参考内容")
        try:
            data = base64.b64decode(self.image, validate=True)
        except (ValueError, binascii.Error):
            raise HTTPException(400, "参考图编码不正确") from None
        if len(data) > 8 * 1024**2 or not valid_image(data, ".jpg"):
            raise HTTPException(400, "请选择有效的参考图，转为 JPEG 后不超过 8 MB")
        return data


class GeneratePayload(BaseModel):
    reference: Reference | None = None
    loras: list[Adapter] = Field(default_factory=list)
    prompt: str
    negative_prompt: str = ""
    lora_id: str = ""  # "" or "output:name.safetensors" or "uploaded:name.safetensors"
    lora_strength: float = 0.85
    # 与「图像生成」页面小白默认一致：首轮 1024×576 (16:9)，默认 Lanczos 1.5× + 二次采样（Turbo 10 步从第 6 步开始）→ 1536×864，一次 2 张。
    aspect: str = DEFAULT_KREA_ASPECT
    num_images: int = 2
    seed: int | None = None
    steps: int = 0  # 0 = auto (8 for turbo, 28 for raw)
    guidance_scale: float = Field(default=0.0, ge=0.0, le=20.0)  # 0 = auto (1.0 for turbo, 5.5 for raw)
    dit_mode: str = "auto"  # auto | turbo | raw
    hires_enabled: bool = True
    hires_scale: float = Field(default=DEFAULT_KREA_HIRES_SCALE, ge=1.0, le=2.0)
    hires_steps: int = Field(default=0, ge=0, le=100)  # 0 = auto (10 for turbo, 25 for raw)
    hires_start_step: int | None = Field(default=None, ge=0, le=99)  # None = auto (6 for turbo, 15 for raw)


class AppState:
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()
        self.gpu_monitor = GpuMonitor()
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

        self.lock = threading.RLock()
        self.closing = False
        self.h3_proc = None
        self.h3_status = {"state": "idle", "message": "等待生成视频"}
        self.gem_proc = None
        self.gem_status = {"state":"idle","message":"选择操作以开始"}
        self.audio_proc = None
        self.audio_status = {"state": "idle", "message": "等待开始", "progress": 0, "logs": []}
        self.files_lock = threading.Lock()
        self.uploads = 0
        self.parts = Uploads(self.custom_loras_dir)
        self.epoch_flag: Path | None = None
        self.train_proc: subprocess.Popen | None = None
        self.download_proc: subprocess.Popen | None = None
        self.transfer: ModelTransfer | None = None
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
        self.initial_train = dict(self.train_status)
        self.initial_gen = dict(self.gen_status)
        self.download_status: dict[str, Any] = {
            "state": "idle",  # idle | running | done | error
            "message": "",
            "logs": [],
        }

    def idle_files(self, func):
        @wraps(func)
        def guarded(*args, **kwargs):
            with self.files_lock:
                if self.busy():
                    raise HTTPException(409, "请等待训练或出图结束后再修改文件")
                return func(*args, **kwargs)
        return guarded

    def busy(self) -> bool:
        return self.closing or any(s["state"] in ("running", "stopping")
                                   for s in (self.train_status, self.gen_status, self.gem_status, self.h3_status,
                                             self.audio_status))

    def runner(self, stage: str) -> list[str]:
        return [str(UI_DIR / "musubi_runner.py"), str(self.models_dir / "qwen3-vl-tokenizer"), stage]

    def missing_runtime(self, training: bool = True) -> list[str]:
        files = [self.musubi_python, UI_DIR / "musubi_runner.py"]
        src = self.musubi_dir / "src" / "musubi_tuner"
        if training:
            files.append(self.musubi_python.parent / "accelerate")
            files.extend(src / f"krea2_{stage}.py" for stage in (
                "cache_latents", "cache_text_encoder_outputs", "train_network"))
        else:
            files.append(src / "krea2_generate_image.py")
        return [str(f) for f in files if not f.is_file()]

    def launch(self, kind: str, cmd: list[str], env: dict[str, str]) -> subprocess.Popen | None:
        with self.lock:
            if self.closing or getattr(self, f"{kind}_status")["state"] != "running":
                return None
            proc = subprocess.Popen(
                cmd, cwd=str(self.repo_root if kind in {"h3", "gem", "audio"} else self.musubi_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", env=env, start_new_session=True,
            )
            setattr(self, f"{kind}_proc", proc)
            return proc

    def stop(self, kind: str) -> JSONResponse:
        with self.lock:
            status = getattr(self, f"{kind}_status")
            if status["state"] != "running":
                return JSONResponse({"ok": True})
            status.update(state="stopping", message="正在停止，请稍候")
            proc = getattr(self, f"{kind}_proc")
        _terminate_proc(proc)
        return JSONResponse({"ok": True})

    def run_worker(self, kind: str, worker) -> None:
        # 停止请求可能发生在两个阶段之间。线程退出前始终保留任务占位。
        with self.lock:
            status = getattr(self, f"{kind}_status")

        def run():
            try:
                worker()
            finally:
                with self.lock:
                    if status["state"] == "stopping":
                        status.update(state="stopped", message="任务已停止")

        try:
            threading.Thread(target=run, daemon=True).start()
        except RuntimeError:
            with self.lock:
                status.update(state="error", message="无法启动后台线程")
            raise

    def cleanup_all(self) -> None:
        with self.lock:
            self.closing = True
            procs = [self.train_proc, self.gen_proc, self.download_proc, self.gem_proc, self.h3_proc, self.audio_proc]
        for proc in procs:
            _terminate_proc(proc)

    def ui_version(self) -> str:
        ver_file = UI_DIR / "VERSION"
        if ver_file.is_file():
            try:
                txt = ver_file.read_text(encoding="utf-8", errors="replace").strip()
                if txt:
                    return txt
            except OSError:
                logger.debug("读取版本号失败", exc_info=True)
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
                data = read_config(hw_file)
                if isinstance(data, dict) and int(data.get("vram_mb", 0)) > 0:
                    return data
            except (OSError, ValueError, TypeError, RecursionError):
                logger.debug("硬件报告无效，改为实时检测", exc_info=True)
        # 实时回退检测
        gpu = self.gpu_monitor.read()
        gpu_name = gpu["name"] if gpu else "未检测到 NVIDIA GPU"
        vram_mb = gpu["total"] // 1024**2 if gpu else 0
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
        tokens = [tok_dir / name for name in ("tokenizer.json", "tokenizer_config.json")]
        tok_ok = all(complete(path) for path in tokens)
        token_sources = {model_storage(path, True, 1) for path in tokens} if tok_ok else set()

        def file_info(p: Path, minimum: int) -> dict[str, Any]:
            part = Path(f"{p}.part")
            downloading = part.exists() or Path(f"{p}.aria2").exists()
            ok = complete(p, minimum)
            try:
                size_gb = round((p if ok or not part.exists() else part).stat().st_size / (1024**3), 2)
            except OSError:
                size_gb = 0.0
            return {"exists": ok, "downloading": downloading and not ok, "size_gb": size_gb,
                    "storage": model_storage(p, ok, minimum), "path": str(p)}

        dit_bf16 = file_info(bf16, 10_000_000_000)
        dit_fp8 = file_info(fp8, 5_000_000_000)
        te_info = file_info(te, 1_000_000_000)
        vae_info = file_info(vae, 100_000_000)
        # 此版 Musubi 只会动态量化原始权重，不能对 Comfy 已量化文件再次量化。
        shared_ready = te_info["exists"] and vae_info["exists"] and tok_ok
        ready = dit_bf16["exists"] and shared_ready
        return {
            "ready": ready,
            "shared_ready": shared_ready,
            "models_dir": str(d),
            "dit_bf16": dit_bf16,
            "dit_fp8": dit_fp8,
            "turbo_bf16": file_info(turbo_bf16, 10_000_000_000),
            "turbo_fp8": file_info(turbo_fp8, 5_000_000_000),
            "text_encoder": te_info,
            "vae": vae_info,
            "tokenizer_ready": tok_ok,
            "tokenizer_storage": next(iter(token_sources)) if len(token_sources) == 1 else None,
        }

    def sanitize_name(self, name: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", (name or "").strip()).strip("_")
        return cleaned[:64] or "my_krea2_lora"

    def project_img_dir(self, project: str, *, create: bool = False) -> Path:
        folder = safe_child_path(self.datasets_root, self.sanitize_name(project))
        path = safe_child_path(folder, "img")
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path

    def list_images(self, project: str) -> list[dict[str, str]]:
        img_dir = self.project_img_dir(project)
        if not img_dir.is_dir():
            return []
        items = []
        for f in sorted(img_dir.iterdir()):
            if f.is_symlink() or not f.is_file() or f.suffix.lower() not in ALLOWED_IMG_EXTS:
                continue
            txt = f.with_suffix(".txt")
            caption = ""
            try:
                if not txt.is_symlink() and txt.is_file():
                    caption = txt.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                pass
            items.append({"name": f.name, "caption": caption,
                          "url": f"/api/images/{quote(self.sanitize_name(project))}/{quote(f.name)}"})
        return items

    def list_all_loras(self) -> list[dict[str, Any]]:
        known = trained_triggers(self.load_history())
        items = []
        for source, folder, tag in (
            ("output", self.output_dir, "自训"),
            ("uploaded", self.custom_loras_dir, "已上传"),
        ):
            for f, st in listed_files(folder, LORA_EXTS):
                items.append({
                    "trigger_word": trigger_for(f"{source}:{f.name}", known),
                    "id": f"{source}:{f.name}", "source": source, "tag": tag, "name": f.name,
                    "size_mb": round(st.st_size / (1024 * 1024), 1), "path": str(f),
                    "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                })
        return items

    def resolve_lora_path(self, lora_id: str) -> Path | None:
        if not lora_id:
            return None
        source, _, name = lora_id.partition(":")
        folder = {"output": self.output_dir, "uploaded": self.custom_loras_dir}.get(source)
        if not folder:
            raise HTTPException(400, "LoRA 来源无效，请重新选择")
        return existing_file(folder, name, LORA_EXTS)

    def adapter_args(self, adapters):
        paths, weights = [], []
        for item in adapters:
            path = self.resolve_lora_path(item.id)
            if not path or not complete(path):
                raise HTTPException(400, "模型不完整，请重新选择 LoRA")
            if str(path) in paths:
                raise HTTPException(400, "同一份 LoRA 只需添加一次")
            paths.append(str(path))
            weights.append(str(item.strength))
        return ["--lora_weight", *paths, "--lora_multiplier", *weights] if paths else []

    def list_gen_images(self) -> list[dict[str, Any]]:
        return [{
            "name": f.name,
            "url": f"/api/gen_images/{quote(f.name)}",
            "download_url": f"/api/download_gen_image/{quote(f.name)}",
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
        } for f, st in listed_files(self.gen_output_dir, ALLOWED_IMG_EXTS)]

    def load_saved_configs(self, *, writing: bool = False) -> dict[str, dict[str, Any]]:
        if not self.saved_configs_file.is_file():
            return {}
        try:
            data = read_config(self.saved_configs_file)
            if isinstance(data, dict) and all(isinstance(item, dict) for item in data.values()):
                return data
            raise ValueError("格式错误")
        except (OSError, ValueError, RecursionError) as exc:
            if writing:
                raise HTTPException(409, "原配置文件无法读取，已保留原件，请先修复配置") from exc
            return {}

    def save_user_config(self, name: str, cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
        clean_name = self.sanitize_name(name)
        all_cfgs = self.load_saved_configs(writing=True)
        all_cfgs[clean_name] = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "config": cfg,
        }
        try:
            text = json.dumps(all_cfgs, ensure_ascii=False, indent=2, allow_nan=False)
        except (ValueError, RecursionError) as exc:
            raise HTTPException(422, "请检查配置中的数值和嵌套层数") from exc
        atomic_write(self.saved_configs_file, text)
        return all_cfgs

    def delete_user_config(self, name: str) -> dict[str, dict[str, Any]]:
        all_cfgs = self.load_saved_configs(writing=True)
        all_cfgs.pop(name, None)
        all_cfgs.pop(self.sanitize_name(name), None)
        atomic_write(self.saved_configs_file, json.dumps(all_cfgs, ensure_ascii=False, indent=2, allow_nan=False))
        return all_cfgs

    def load_history(self, *, writing: bool = False) -> list[dict[str, Any]]:
        if not self.history_file.is_file():
            return []
        try:
            data = read_config(self.history_file)
            if isinstance(data, list) and all(isinstance(item, dict) for item in data):
                return data
            raise ValueError("历史记录格式错误")
        except (OSError, ValueError, RecursionError):
            if writing:
                raise
            return []

    def append_history(self, entry: dict[str, Any]) -> None:
        try:
            hist = [entry, *self.load_history(writing=True)[:29]]
            atomic_write(self.history_file, json.dumps(hist, ensure_ascii=False, indent=2, allow_nan=False))
        except (OSError, ValueError, RecursionError):
            logger.exception("未能保存训练历史")

    def resolve_train_params(self, payload: TrainPayload) -> dict[str, Any]:
        count = len(self.list_images(payload.project)) if not payload.epochs or not payload.num_repeats else 0
        preset = recommend_preset(payload.preset, count)
        models = self.check_models()
        hw = self.hardware_info()
        vram_mb = int(hw.get("vram_mb", 24576))

        use_fp8 = (
            payload.vram_mode == "low_vram"
            or (payload.vram_mode == "auto" and bool(hw.get("recommended_fp8", True)))
        )
        dit_path = models["dit_bf16"]["path"]
        if payload.blocks_to_swap is not None and payload.blocks_to_swap >= 0:
            if payload.blocks_to_swap > 26:
                raise HTTPException(400, "Krea 2 最多可交换 26 个块")
            blocks_to_swap = payload.blocks_to_swap
        else:
            blocks_to_swap = 20 if vram_mb < 18000 else (12 if use_fp8 else 0)

        turbo_dit_path = ""
        if payload.use_turbo_dit:
            if blocks_to_swap:
                raise HTTPException(400, "Turbo 训练预览与显存块交换不能同时启用，请关闭预览或将块交换设为 0")
            if not models["turbo_bf16"]["exists"]:
                raise HTTPException(400, "请先下载 Turbo BF16 预览模型，或关闭 Turbo 训练预览")
            turbo_dit_path = models["turbo_bf16"]["path"]

        epochs = max(1, min(200, int(payload.epochs or preset["default_epochs"])))
        save_every = int(payload.save_every_n_epochs) if payload.save_every_n_epochs > 0 else max(1, epochs // 4)
        save_every = max(1, min(epochs, save_every))
        save_precision = payload.save_precision if payload.save_precision in {"bf16", "fp16", "fp32"} else "bf16"
        res = max(512, min(1536, int(payload.resolution)))
        batch_size = max(1, min(8, int(payload.train_batch_size)))
        grad_accum = max(1, min(16, int(payload.gradient_accumulation_steps)))
        num_repeats = max(1, min(50, int(payload.num_repeats) if payload.num_repeats > 0 else int(preset["num_repeats"])))
        lr = (payload.learning_rate or "").strip() or str(preset["learning_rate"])
        try:
            rate = float(lr)
        except ValueError:
            rate = math.nan
        if not math.isfinite(rate) or rate <= 0:
            raise HTTPException(400, "学习率必须是正数，例如 1e-4")
        lr = str(rate)
        if not all(map(math.isfinite, (payload.max_grad_norm, payload.sigmoid_scale,
                                       payload.discrete_flow_shift, payload.guidance_scale))):
            raise HTTPException(400, "请填写有效的数字参数")
        if not 0 <= payload.seed < 2**32:
            raise HTTPException(400, "训练种子应为 0 到 4294967295 之间的整数")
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
        } else preset["timestep_sampling"]
        sigmoid_scale = max(0.1, min(10.0, float(payload.sigmoid_scale)))
        flow_shift = float(payload.discrete_flow_shift) if payload.discrete_flow_shift > 0 else float(preset["discrete_flow_shift"])
        guidance_scale = max(0.0, min(20.0, float(payload.guidance_scale)))
        seed = int(payload.seed)

        proj = self.sanitize_name(payload.project)
        img_dir = self.project_img_dir(proj)
        proj_dir = img_dir.parent
        cache_dir = safe_child_path(proj_dir, "cache")
        output_name = proj
        if any(self.output_dir.glob(f"{proj}*.safetensors")) or any(self.output_dir.glob(f"{proj}*-state")):
            output_name = f"{proj}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"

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
            f'output_name = {json.dumps(output_name)}',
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
            "output_name": output_name,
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


class UploadLimit:
    """在 FastAPI 解析大 JSON 之前限制请求体，二进制权重另有流式大小校验。"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] in {"POST", "PATCH", "DELETE"}:
            request = Request(scope)
            if request.headers.get("sec-fetch-site") == "cross-site":
                response = JSONResponse({"detail": "请在工作台页面中执行操作"}, status_code=403)
                return await response(scope, receive, send)
            if scope["method"] == "DELETE":
                return await self.app(scope, receive, send)
            path = scope["path"]
            limit = {"/api/h3/upload_ref_video": 80 * 1024**2, "/api/h3/train": 32 * 1024**2, "/api/h3/start": 40 * 1024**2, "/api/generate": 12 * 1024**2, "/api/upload_images": 210 * 1024**2, "/api/upload_lora": MAX_LORA_BYTES, "/api/audio/refs": 101 * 1024**2}
            audio_voice_upload = path == "/api/audio/voices" or (path.startswith("/api/audio/voices/") and path.endswith("/index"))
            maximum = 601 * 1024**2 if audio_voice_upload else limit.get(path, 2 * 1024**2)
            size = request.headers.get("content-length", "0")
            streamed = path in {"/api/upload_lora", "/api/audio/refs"} or audio_voice_upload
            if "content-length" not in request.headers and "transfer-encoding" in request.headers and not streamed:
                response = JSONResponse({"detail": "请提供上传内容大小"}, status_code=411)
                return await response(scope, receive, send)
            if not size.isdecimal() or len(size) > 12 or int(size) > maximum:
                response = JSONResponse({"detail": "请求过大，请分批上传或缩小文件"}, status_code=413)
                return await response(scope, receive, send)
        await self.app(scope, receive, send)


def create_app(repo_root: Path) -> FastAPI:
    state = AppState(repo_root)
    running_version = state.ui_version()

    def sweep_parts():
        with state.files_lock:
            state.parts.expire()

    async def expire_parts():
        while True:
            await asyncio.sleep(60)
            await asyncio.to_thread(sweep_parts)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        cleanup = asyncio.create_task(expire_parts())
        atexit.register(state.cleanup_all)
        try:
            yield
        finally:
            cleanup.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup
            with state.files_lock:
                state.parts.clear()
            atexit.unregister(state.cleanup_all)
            state.cleanup_all()

    app = FastAPI(title="出图工作台", lifespan=lifespan)

    @app.exception_handler(OSError)
    async def file_error(_request: Request, exc: OSError) -> JSONResponse:
        logger.error("文件操作失败", exc_info=exc)
        return JSONResponse({"detail": "文件操作失败，请检查磁盘空间、挂载和读写权限"}, status_code=500)

    app.add_middleware(UploadLimit)
    if __package__:
        from . import audio_backend, gem_backend, h3_backend, uninstall
    else:
        import audio_backend
        import gem_backend
        import h3_backend
        import uninstall
    gem_backend.install(app, state)
    h3_backend.install(app, state)
    audio_backend.install(app, state)
    uninstall.install(app, state)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = UI_DIR / "index.html"
        return HTMLResponse(
            html_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/transfer-worker.js")
    def transfer_script():
        return FileResponse(UI_DIR / "transfer-worker.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/gem.js")
    def gem_script():
        return FileResponse(UI_DIR / "gem.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/studio.js")
    def studio_script():
        return FileResponse(UI_DIR / "studio.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/app.css")
    def app_styles():
        return FileResponse(UI_DIR / "app.css", media_type="text/css", headers={"Cache-Control": "no-store"})

    @app.get("/ui.js")
    def ui_script():
        return FileResponse(UI_DIR / "ui.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/prompt-optimizer.js")
    def prompt_optimizer_script():
        return FileResponse(UI_DIR / "prompt-optimizer.js", media_type="text/javascript",
                            headers={"Cache-Control": "no-store"})

    preset_art_files = {f"preset-{key}.jpg" for key in ("single", "duo", "group", "style")}

    @app.get("/preset-art/{name}")
    def preset_art(name: str):
        if name not in preset_art_files:
            raise HTTPException(404, "展示图不存在")
        return FileResponse(UI_DIR / "preset_art" / name, media_type="image/jpeg",
                            headers={"Cache-Control": "public, max-age=86400"})

    @app.post("/api/prompt/optimize")
    def optimize_prompt_text(payload: OptimizePayload) -> JSONResponse:
        if not payload.prompt.strip():
            raise HTTPException(400, "请先输入需要优化的提示词")
        try:
            return JSONResponse(optimize_prompt(payload.prompt, payload.target, payload.language))
        except ValueError:
            raise HTTPException(400, "请先输入需要优化的提示词") from None

    @app.get("/api/samples/{filename}")
    def get_sample(filename: str):
        return FileResponse(existing_file(safe_child_path(state.output_dir, "sample"), filename, ALLOWED_IMG_EXTS))

    @app.post("/api/prompts/preview")
    def preview_prompts(payload: TrainPayload):
        images = payload.compose(state.list_images(payload.project))
        return {"common": payload.global_caption(), "draft": payload.trait_description(),
                "captions": {im["name"]: im["caption"] for im in images}}

    @app.get("/split.js")
    def splitter_script():
        return FileResponse(UI_DIR / "split.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/api/privacy/preview")
    def privacy_preview():
        with state.files_lock, state.lock:
            if state.busy() or state.uploads or state.parts.active() or state.download_status["state"] == "running":
                raise HTTPException(409, "任务进行中，请结束后再清理")
            return JSONResponse(inventory(state)[2], headers={"Cache-Control": "no-store"})

    @app.post("/api/privacy/clear")
    def privacy_clear(payload: dict[str, str]):
        if payload.get("confirm") != "清除隐私":
            raise HTTPException(400, "请输入清除隐私以确认")
        with state.files_lock, state.lock:
            if state.busy() or state.uploads or state.parts.active() or state.download_status["state"] == "running":
                raise HTTPException(409, "任务进行中，请结束后再清理")
            result = clear_private(state, payload.get("token", ""))
            state.parts.clear()
            return result

    @app.get("/api/update-status")
    def update_status():
        with state.files_lock, state.lock:
            busy = state.busy() or state.uploads or state.parts.active() or state.download_status["state"] == "running"
            return Response(status_code=409 if busy else 204, headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def get_status(project: str = "my_krea2_lora") -> JSONResponse:
        with state.lock:
            train = dict(state.train_status)
            train["logs"] = list(state.train_status["logs"][-80:])
            dl = dict(state.download_status)
            if state.transfer and dl["state"] == "running":
                dl["transfer"] = state.transfer.snapshot()
            dl["logs"] = list(state.download_status["logs"][-40:])
            gen = dict(state.gen_status)
            gen["logs"] = list(state.gen_status["logs"][-50:])
        loras = state.list_all_loras()
        images = state.list_images(project)
        sample_dir = state.output_dir / "sample"
        samples = []
        if sample_dir.is_dir() and not sample_dir.is_symlink():
            prefix = state.sanitize_name(project)
            pattern = re.compile(re.escape(prefix) + r"(?:_\d{8}_\d{6}_[a-f0-9]{4})?_e(\d+)_(\d+)_\d+_(\d+)_\d+\.png")
            for path, stat in listed_files(sample_dir, ALLOWED_IMG_EXTS):
                match = pattern.fullmatch(path.name)
                if match:
                    epoch, scene, seed = map(int, match.groups())
                    samples.append({"url": "/api/samples/" + quote(path.name), "epoch": epoch, "scene": scene + 1,
                                    "seed": seed, "mtime": stat.st_mtime_ns})
        hardware = state.hardware_info()
        disks = disk_usage({
            "models": state.models_dir, "dataset": state.datasets_root,
            "outputs": state.output_dir, "generated": state.gen_output_dir,
            "uploads": state.custom_loras_dir, "system": Path("/"),
        })
        # Keep the old field usable for clients without the resource panel.
        free = disks[0]["free"]
        hardware["disk_free_gb"] = round(free / 1024**3, 2) if free is not None else None
        return JSONResponse({
            "ui_version": running_version,
            "pro_port": state.pro_port(),
            "hardware": hardware,
            "resources": {
                "disks": disks, "memory": memory_usage(),
                "gpu": state.gpu_monitor.read(), "cpu_cores": cpu_capacity(),
            },
            "models": state.check_models(),
            "train": train,
            "download": dl,
            "generate": gen,
            "images": images,
            "samples": sorted(samples, key=lambda item: -item["mtime"])[:48],
            "outputs": [{k: item[k] for k in ("name", "size_mb", "mtime")} for item in loras if item["source"] == "output"],
            "loras": loras,
            "gen_images": state.list_gen_images(),
            "presets": {key: recommend_preset(key, len(images)) for key in PRESETS},
            "saved_configs": state.load_saved_configs(),
            "history": state.load_history(),
        })

    @app.post("/api/import_toml")
    def import_toml(payload: dict[str, str]) -> JSONResponse:
        try:
            config = tomllib.loads(payload.get("text", ""))
            return JSONResponse(config)
        except (ValueError, TypeError, RecursionError) as exc:
            raise HTTPException(400, "TOML 配置格式有误，请检查参数和引号") from exc

    @app.post("/api/configs/save")
    def save_config(payload: SaveConfigPayload) -> JSONResponse:
        if not (payload.name or "").strip():
            raise HTTPException(status_code=400, detail="请输入配置名称")
        with state.lock:
            cfgs = state.save_user_config(payload.name, payload.config)
        return JSONResponse({"ok": True, "saved_configs": cfgs})

    @app.delete("/api/configs/{name}")
    def delete_config(name: str) -> JSONResponse:
        with state.lock:
            cfgs = state.delete_user_config(name)
        return JSONResponse({"ok": True, "saved_configs": cfgs})

    @app.post("/api/validate_train")
    def validate_train(payload: TrainPayload) -> JSONResponse:
        plan = state.resolve_train_params(payload)
        models = plan["models"]
        images = payload.compose(state.list_images(plan["proj"]))
        fallback = (images[0]["caption"] if images else "") or plan["proj"]
        samples = payload.samples(plan, fallback)
        checks: list[dict[str, str]] = []
        has_error = False

        if not plan["vram_mb"]:
            has_error = True
            checks.append({"level": "error", "title": "未检测到 GPU", "detail": "请确认实例已启用 NVIDIA 显卡"})
        if models["ready"]:
            checks.append({"level": "ok", "title": "底模文件完整", "detail": f"DiT={Path(plan['dit_path']).name}，VAE、Qwen3-VL、分词器均已就绪"})
        else:
            has_error = True
            checks.append({"level": "error", "title": "缺少 Krea 2 必要底模", "detail": "请在「运行环境」里点击「下载缺失模型」"})

        if len(images) >= 10:
            checks.append({"level": "ok", "title": f"已读到训练图片（{len(images)} 张）", "detail": f"重复次数 {plan['num_repeats']}，共 {len(images) * plan['num_repeats']} 张次/轮"})
        elif len(images) >= 1:
            checks.append({"level": "warn", "title": f"训练图片偏少（仅 {len(images)} 张）", "detail": "可以训练，但建议准备 10~30 张清晰无水印图片效果更稳"})
        else:
            has_error = True
            checks.append({"level": "error", "title": "尚未上传训练图片", "detail": "请先在「训练图片」上传至少 1 张训练图片"})

        if samples:
            interval = payload.sample_interval or plan["save_every"]
            checks.append({"level": "ok", "title": f"每 {interval} 轮生成 {len(samples)} 张测试图",
                           "detail": f"固定种子 {samples[0]['seed']}，首个场景为 {samples[0]['prompt']}"})
        empty_caps = sum(1 for im in images if not im.get("caption"))
        if images:
            duplicates = duplicate_images(plan["img_dir"])
            if duplicates:
                checks.append({"level": "warn", "title": f"发现 {len(duplicates)} 张完全重复的图片",
                               "detail": "、".join(duplicates[:3]) + "。重复图会被多学几遍，建议每组只留一张。"})
        if len(images) > 1 and len({im["caption"].strip() for im in images}) == 1 and not empty_caps:
            detail = "逐张描述不同的服装、表情、动作和场景，避免把它们固定在角色上。"
            if payload.preset == "style":
                detail = "逐张写清画面里有谁、在做什么、在哪里；线条、笔触、上色、光影和色调都留给触发词，不要写进描述，这样画风才会牢牢绑定到触发词。"
            elif payload.preset in {"anime_duo", "anime_group"}:
                detail = "逐张写清每位角色的位置、发色、服装、表情和动作，避免只描述其中一人或让多人共用同一套外观。"
            checks.append({"level": "warn", "title": "每张图的描述都一样", "detail": detail})
        elif images and empty_caps == 0:
            checks.append({"level": "ok", "title": "图片描述 (Caption) 完整", "detail": "所有训练图片都已写入触发词/描述"})
        elif images:
            checks.append({"level": "warn", "title": f"有 {empty_caps} 张图片未填描述", "detail": "建议点一下「批量写入」，把触发词自动写入每张图"})
        if payload.preset == "style" and images and not payload.trigger_word.strip():
            checks.append({"level": "warn", "title": "画风训练建议填写专属触发词",
                           "detail": "例如 my_artist_style。训练时把笔触、光影留给触发词，出图时带上它并配合画风 LoRA，还原度会明显更稳。"})

        vram_gb = round(plan["vram_mb"] / 1024)
        if not plan["use_fp8"] and plan["vram_mb"] < 30000:
            checks.append({"level": "warn", "title": f"显存可能吃紧（当前 {vram_gb}GB）", "detail": "建议将显存策略改为「自动适配」或「省显存 FP8」，避免爆显存"})
        else:
            checks.append({"level": "ok", "title": f"显存策略合理（{vram_gb}GB 显存）", "detail": f"FP8={plan['use_fp8']}，Swap={plan['blocks_to_swap']}，分辨率={plan['res']}×{plan['res']}"})

        missing = state.missing_runtime()
        if missing:
            has_error = True
            checks.append({"level": "error", "title": "Musubi 训练环境不完整", "detail": "、".join(missing)})

        return JSONResponse({
            "ok": not has_error,
            "checks": checks,
            "toml_preview": plan["toml_preview"],
        })

    @app.post("/api/download_models")
    def download_models(payload: DownloadModelsPayload) -> JSONResponse:
        variant = "bf16" if payload.variant == "auto" else payload.variant
        with state.lock:
            if state.busy():
                raise HTTPException(409, "请等待训练或出图结束后再下载模型")
            if state.download_status["state"] == "running" or (
                state.download_proc and state.download_proc.poll() is None
            ):
                return JSONResponse({"ok": True, "message": "模型正在下载中"})
            script = state.repo_root / "krea2_easy_scripts" / "download_models.sh"
            if not script.is_file():
                raise HTTPException(status_code=500, detail=f"找不到下载脚本: {script}")
            state.transfer = ModelTransfer(state.check_models(), variant == "both", payload.include_turbo, fp8_only=variant == "fp8")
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
                    if state.closing:
                        _terminate_proc(proc)
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean = line.rstrip("\n")
                    if clean:
                        with state.lock:
                            if state.transfer and state.transfer.feed(clean):
                                continue
                            state.download_status["logs"].append(clean)
                            state.download_status["logs"] = state.download_status["logs"][-200:]
                            state.download_status["message"] = clean
                rc = proc.wait()
                with state.lock:
                    state.download_status["state"] = "done" if rc == 0 else "error"
                    state.download_status["message"] = "模型下载完成！" if rc == 0 else f"下载异常退出 (code={rc})"
            except Exception as exc:
                logger.exception("后台任务异常")
                _terminate_proc(proc)
                with state.lock:
                    state.download_status["state"] = "error"
                    state.download_status["message"] = f"下载失败: {exc}"
            finally:
                if proc and proc.stdout:
                    with suppress(OSError):
                        proc.stdout.close()
                with state.lock:
                    if state.download_proc is proc:
                        state.download_proc = None

        state.run_worker("download", _worker)
        return JSONResponse({"ok": True})

    def save_image(img_dir, raw_name, img_bytes, caption, occupied):
        ext = Path(raw_name).suffix.lower()
        stem = Path(raw_name).stem
        candidate = stem
        serial = 1
        while candidate.casefold() in occupied:
            serial += 1
            candidate = f"{stem}_{serial}"
        target = safe_child_path(img_dir, candidate + ext)
        atomic_write(target, img_bytes)
        atomic_write(target.with_suffix(".txt"), caption or "masterpiece, best quality, anime illustration")
        occupied.add(candidate.casefold())
        return target.name

    def upload_directory(kind):
        return {"gem_lora": state.repo_root / "output_anima_loras",
                "h3_lora": state.repo_root / "output_h3_loras"}.get(kind, state.custom_loras_dir)

    @app.post("/api/uploads/begin")
    def begin_upload(spec: Manifest):
        spec.name = safe_filename(spec.name, fallback="")
        image = spec.kind == "image"
        if Path(spec.name).suffix.lower() not in (ALLOWED_IMG_EXTS if image else LORA_EXTS):
            raise HTTPException(400, "不支持的文件格式")
        if spec.size > (MAX_SINGLE_IMG_BYTES if image else MAX_LORA_BYTES):
            raise HTTPException(413, "文件过大")
        with state.files_lock:
            if image and state.busy():
                raise HTTPException(409, "请等待训练或生成结束后再上传图片")
            if not image:
                if spec.kind in {"gem_lora", "h3_lora"} and len(Path(spec.name).stem) > 180:
                    raise HTTPException(400, "LoRA 文件名过长，请缩短后重试")
                lora_dir = upload_directory(spec.kind)
                lora_dir.mkdir(parents=True, exist_ok=True)
                if safe_child_path(lora_dir, spec.name).exists():
                    raise HTTPException(409, "已上传同名 LoRA，请换个名称再上传")
            item = state.parts.begin(spec)
            return {"received": item.received}

    @app.post("/api/uploads/{token}/part")
    def upload_part(token: str, offset: int, data: bytes = Body(..., media_type="application/octet-stream")):
        with state.files_lock:
            item = state.parts.get(token)
            if item.receipt is None:
                item.append(offset, data)
            return {"received": item.received}

    @app.post("/api/uploads/{token}/finish")
    def finish_upload(token: str):
        with state.files_lock:
            item = state.parts.get(token)
            if item.receipt is not None:
                return item.receipt
            spec = item.spec
            if item.received != spec.size or item.path.stat().st_size != spec.size:
                raise HTTPException(409, "上传还未完成")
            if spec.kind == "image":
                if state.busy():
                    raise HTTPException(409, "请等待训练或生成结束后再上传图片")
                data = item.path.read_bytes()
                if not valid_image(data, Path(spec.name).suffix.lower()):
                    item.path.unlink()
                    item.receipt = {"saved": 0, "reason": "图片损坏或格式不符"}
                    return item.receipt
                folder = state.project_img_dir(spec.project, create=True)
                caption = spec.trigger.strip()
                if spec.caption_from_filename:
                    stem = Path(spec.name).stem.strip()
                    if stem and stem.casefold() != caption.casefold():
                        caption = f"{caption}, {stem}" if caption else stem
                name = save_image(folder, spec.name, data, caption, {p.stem.casefold() for p in folder.iterdir()})
                item.path.unlink()
                item.receipt = {"saved": 1, "name": name}
            else:
                lora_dir = upload_directory(spec.kind)
                lora_dir.mkdir(parents=True, exist_ok=True)
                target = safe_child_path(lora_dir, spec.name)
                if not complete(item.path, 1024, target.name):
                    raise HTTPException(400, "请上传完整的 safetensors 权重文件")
                with state.lock:
                    if target.exists():
                        raise HTTPException(409, "已上传同名 LoRA，请换个名称再上传")
                    item.path.replace(target)
                item.receipt = {"name": target.name} if spec.kind in {"gem_lora", "h3_lora"} else {"id": f"uploaded:{target.name}"}
            return item.receipt

    @app.delete("/api/uploads/{token}")
    def cancel_upload(token: str):
        with state.files_lock:
            state.parts.discard(token)
        return {"ok": True}

    @app.post("/api/upload_images")
    @state.idle_files
    def upload_images(payload: UploadPayload) -> JSONResponse:
        img_dir = state.project_img_dir(payload.project, create=True)
        saved = 0
        skipped = 0
        trigger = payload.trigger_word.strip()
        occupied = {p.stem.casefold() for p in img_dir.iterdir()}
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
                img_bytes = base64.b64decode(b64_part, validate=True)
            except (binascii.Error, ValueError):
                skipped += 1
                continue
            if not img_bytes or len(img_bytes) > MAX_SINGLE_IMG_BYTES or not valid_image(img_bytes, ext):
                skipped += 1
                continue
            save_image(img_dir, raw_name, img_bytes, trigger, occupied)
            saved += 1
        return JSONResponse({
            "ok": True,
            "saved": saved,
            "skipped": skipped,
            "images": state.list_images(payload.project),
        })

    @app.post("/api/captions/batch")
    @state.idle_files
    def batch_captions(payload: CaptionBatchPayload) -> JSONResponse:
        img_dir = state.project_img_dir(payload.project, create=True)
        trigger = payload.trigger_word.strip()
        desc = payload.default_caption.strip()
        full_text = ", ".join(p for p in (trigger, desc) if p) or "masterpiece, best quality, anime illustration"
        updated = 0
        for f in sorted(img_dir.iterdir()):
            if not f.is_symlink() and f.is_file() and f.suffix.lower() in ALLOWED_IMG_EXTS:
                txt = safe_child_path(img_dir, f.with_suffix(".txt").name)
                if payload.overwrite or not txt.is_file():
                    atomic_write(txt, full_text)
                    updated += 1
                elif trigger:
                    old = txt.read_text(encoding="utf-8", errors="replace").strip()
                    if trigger not in (tag.strip() for tag in old.split(",")):
                        atomic_write(txt, f"{trigger}, {old}" if old else trigger)
                        updated += 1
        return JSONResponse({"ok": True, "updated": updated, "images": state.list_images(payload.project)})

    @app.post("/api/captions/single")
    @state.idle_files
    def single_caption(payload: SingleCaptionPayload) -> JSONResponse:
        img_dir = state.project_img_dir(payload.project)
        target = existing_file(img_dir, payload.filename, ALLOWED_IMG_EXTS)
        atomic_write(target.with_suffix(".txt"), payload.caption.strip())
        return JSONResponse({"ok": True})

    @app.get("/api/images/{project}/{filename}")
    def get_image(project: str, filename: str) -> FileResponse:
        target = existing_file(state.project_img_dir(project), filename, ALLOWED_IMG_EXTS)
        return FileResponse(target)

    def remove_training_images(project: str, filenames: list[str]) -> int:
        if not filenames:
            return 0
        folder = state.project_img_dir(project)
        targets = {existing_file(folder, name, ALLOWED_IMG_EXTS) for name in filenames}
        cache = safe_child_path(folder.parent, "cache")
        stems = {p.stem for p in targets}
        (folder.parent / "training_captions.jsonl").unlink(missing_ok=True)
        for path in targets:
            path.unlink()
        for other in folder.iterdir():
            if other.suffix.lower() in ALLOWED_IMG_EXTS:
                stems.discard(other.stem)
        for stem in stems:
            (folder / (stem + ".txt")).unlink(missing_ok=True)
        if cache.is_dir():
            for path in cache.iterdir():
                match = re.fullmatch(r"(.+)_(?:[0-9]+x[0-9]+_kr2|kr2_te)\.safetensors", path.name)
                if match and match[1] in stems and path.is_file():
                    path.unlink()
        return len(targets)

    @app.delete("/api/images/{project}/{filename}")
    @state.idle_files
    def delete_image(project: str, filename: str) -> JSONResponse:
        remove_training_images(project, [filename])
        return JSONResponse({"ok": True})

    @app.post("/api/images/batch_delete")
    @state.idle_files
    def delete_training_images(payload: ImageSelection):
        return {"deleted": remove_training_images(payload.project, payload.filenames)}

    @app.post("/api/start_train")
    def start_train(payload: TrainPayload) -> JSONResponse:
        with state.files_lock, state.lock:
            if state.busy() or state.download_status["state"] == "running":
                raise HTTPException(409, "已有任务正在运行或停止中，请稍后再试")
            state.train_status = dict(state.initial_train, state="running", message="正在准备训练", logs=[])

        try:
            plan = state.resolve_train_params(payload)
            models = plan["models"]
            if not plan["vram_mb"]:
                raise HTTPException(400, "请确认实例已启用 NVIDIA 显卡")
            if not models["ready"]:
                raise HTTPException(status_code=400, detail="Krea 2 模型尚未下载完整，请先点击【一键下载缺失模型】")

            proj = plan["proj"]
            images = payload.compose(state.list_images(proj))
            if len(images) < 1:
                raise HTTPException(status_code=400, detail="请先在「训练图片」上传至少 1 张训练图片（建议 10~30 张）")

            missing = state.missing_runtime()
            if missing:
                raise HTTPException(400, f"Musubi 训练环境不完整，请重新安装：{'、'.join(missing)}")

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
            samples = payload.samples(plan, images[0]["caption"] or proj)
            source = f"image_directory = {json.dumps(str(img_dir))}"
            if payload.character_enabled:
                manifest = proj_dir / "training_captions.jsonl"
                atomic_write(manifest, "".join(json.dumps({
                    "image_path": str(img_dir / im["name"]), "caption": im["caption"]
                }, ensure_ascii=False) + "\n" for im in images))
                source = f"image_jsonl_file = {json.dumps(str(manifest))}"
            atomic_write(dataset_toml,
                f"""[general]
resolution = [{res}, {res}]
caption_extension = ".txt"
batch_size = {plan["batch_size"]}
enable_bucket = {"true" if plan["enable_bucket"] else "false"}
bucket_no_upscale = {"true" if plan["bucket_no_upscale"] else "false"}

[[datasets]]
{source}
cache_directory = {json.dumps(str(cache_dir))}
num_repeats = {plan["num_repeats"]}
""",
            )

            epochs = plan["epochs"]
            py = str(state.musubi_python)
            accelerate_bin = str(state.musubi_python.parent / "accelerate")
            vae_path = models["vae"]["path"]
            te_path = models["text_encoder"]["path"]
            src_dir = state.musubi_dir / "src" / "musubi_tuner"

            train_cmd = [
                accelerate_bin, "launch", "--num_processes", "1", "--num_machines", "1", "--dynamo_backend", "no",
                "--num_cpu_threads_per_process", "1", "--mixed_precision", "bf16",
                *state.runner("train"),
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
                "--output_name", plan["output_name"],
            ]
            if plan["grad_ckpt"]:
                train_cmd.append("--gradient_checkpointing")
            if plan["save_state"]:
                train_cmd.append("--save_state")
            if use_fp8 or "fp8" in Path(dit_path).name.lower():
                train_cmd.extend(["--fp8_base", "--fp8_scaled"])
            if blocks_to_swap > 0:
                train_cmd.extend(["--blocks_to_swap", str(blocks_to_swap)])
            if samples:
                sample = proj_dir / "sample.json"
                atomic_write(sample, json.dumps(samples, ensure_ascii=False))
                train_cmd.extend(["--text_encoder", te_path, "--sample_prompts", str(sample),
                                  "--sample_every_n_epochs", str(payload.sample_interval or plan["save_every"])])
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
                    [py, *state.runner("cache"), "--dataset_config", str(dataset_toml), "--text_encoder", te_path, "--batch_size", "1"],
                ),
                (
                    "第 3/3 步：正在训练 Krea 2 LoRA...",
                    train_cmd,
                ),
            ]
            state.append_history({
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "project": proj,
                "output_name": plan["output_name"],
                "preset": preset["label"],
                "epochs": epochs,
                "resolution": res,
                "lr": plan["lr"],
                "network_dim": plan["net_dim"],
                "network_alpha": plan["net_alpha"],
                "config": dict(payload),
            })
        except Exception:
            with state.lock:
                state.train_status.update(state="idle", message="等待开始训练")
            raise

        with state.lock:
            if state.train_status["state"] == "stopping":
                state.train_status.update(state="stopped", message="任务已停止")
                return JSONResponse({"ok": True})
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

            epoch_flag = state.epoch_flag = state.config_dir / f".stop-{uuid.uuid4().hex}"

        def _train_worker() -> None:
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            env["HF_HUB_OFFLINE"] = "1"
            env["PYTHONPATH"] = str(state.musubi_dir / "src")
            env["KREA_EPOCH_FLAG"] = str(epoch_flag)
            loss_re = re.compile(r"(?:avr_loss|loss)[=:]\s*([0-9.]+)", re.IGNORECASE)

            try:
                for idx, (label, cmd) in enumerate(stages, start=1):
                    with state.lock:
                        if state.train_status["state"] != "running":
                            return
                        state.train_status["stage"] = label
                        state.train_status["stage_index"] = idx
                        state.train_status["message"] = label
                        state.train_status["logs"].append(f"=== {label} ===")

                    proc: subprocess.Popen | None = None
                    try:
                        proc = state.launch("train", cmd, env)
                        if proc is None:
                            return
                        assert proc.stdout is not None
                        for line in proc.stdout:
                            clean = line.rstrip("\n")
                            if not clean:
                                continue
                            with state.lock:
                                state.train_status["logs"].append(clean)
                                state.train_status["logs"] = state.train_status["logs"][-300:]
                                if idx == 3:
                                    update_progress(state.train_status, clean)
                                    if "[KREA] epoch-stop ready" in clean:
                                        state.train_status["can_finish_epoch"] = True
                                    ended = re.search(r"\[KREA\] completed-epoch=(\d+)", clean)
                                    if ended:
                                        state.train_status.update(finished_epoch=int(ended[1]), message="本轮已完成，正在保存最终模型…")
                                elif idx == 1:
                                    state.train_status["progress"] = max(state.train_status["progress"], 10)
                                elif idx == 2:
                                    state.train_status["progress"] = max(state.train_status["progress"], 18)

                                m_loss = loss_re.search(clean)
                                if m_loss:
                                    state.train_status["loss"] = m_loss.group(1)

                        rc = proc.wait()
                    finally:
                        _terminate_proc(proc)
                        if proc and proc.stdout:
                            with suppress(OSError):
                                proc.stdout.close()
                        with state.lock:
                            if state.train_proc is proc:
                                state.train_proc = None

                    with state.lock:
                        if state.train_status["state"] != "running":
                            return
                    if rc != 0:
                        with state.lock:
                            if state.train_status["state"] != "running":
                                return
                            state.train_status["state"] = "error"
                            state.train_status["message"] = f"{label} 失败 (exit={rc})，请查看下方日志"
                        return

                with state.lock:
                    if state.train_status["state"] != "running":
                        return
                    if not complete(state.output_dir / f"{plan['output_name']}.safetensors"):
                        raise RuntimeError("训练程序未写出完整的 LoRA 文件，请检查磁盘空间和日志")
                    state.train_status["state"] = "done"
                    state.train_status["progress"] = 100
                    ended = state.train_status.get("finished_epoch")
                    result = f"已在第 {ended} 轮结束" if ended else "训练完成"
                    state.train_status["message"] = f"{result}，已保存 {plan['output_name']}.safetensors"
            except Exception as exc:
                logger.exception("后台任务异常")
                with state.lock:
                    if state.train_status["state"] != "running":
                        return
                    state.train_status["state"] = "error"
                    state.train_status["message"] = f"训练异常: {exc}"

            finally:
                epoch_flag.unlink(missing_ok=True)

        state.run_worker("train", _train_worker)
        return JSONResponse({"ok": True})

    @app.post("/api/finish_epoch")
    def finish_epoch(payload: dict[str, int]):
        with state.lock:
            t = state.train_status
            if (t["state"] != "running" or not state.epoch_flag or not t.get("can_finish_epoch") or not t["epoch"]
                    or t["epoch"] != payload.get("epoch") or t["epoch"] >= t["total_epochs"]
                    or t.get("finish_after") or t.get("epoch_progress") == 100):
                raise HTTPException(409, "训练轮次已变更或正在保存，请刷新查看")
            atomic_write(state.epoch_flag, str(t["epoch"]))
            t["finish_after"] = t["epoch"]
            return {"epoch": t["epoch"]}

    @app.post("/api/stop_train")
    def stop_train() -> JSONResponse:
        return state.stop("train")

    @app.get("/api/download_uploaded/{filename}")
    def download_uploaded(filename: str, start: int | None = None, version: str = ""):
        path = existing_file(state.custom_loras_dir, filename, LORA_EXTS)
        return downloadable(path, start, version)

    @app.get("/api/download_lora/{filename}")
    def download_lora(filename: str, start: int | None = None, version: str = ""):
        target = existing_file(state.output_dir, filename, LORA_EXTS)
        return downloadable(target, start, version)

    @app.delete("/api/outputs/{filename}")
    @state.idle_files
    def delete_output_lora(filename: str) -> JSONResponse:
        target = existing_file(state.output_dir, filename, LORA_EXTS)
        target.unlink()
        return JSONResponse({"ok": True, "deleted": 1})

    @app.post("/api/uploaded/batch_delete")
    @state.idle_files
    def delete_uploaded(payload: BatchDeletePayload):
        paths = {existing_file(state.custom_loras_dir, name, LORA_EXTS) for name in payload.filenames}
        for path in paths:
            path.unlink()
        return {"deleted": len(paths)}

    @app.post("/api/outputs/batch_delete")
    @state.idle_files
    def batch_delete_output_loras(payload: BatchDeletePayload) -> JSONResponse:
        deleted = 0
        for name in payload.filenames:
            try:
                target = existing_file(state.output_dir, name, LORA_EXTS)
            except HTTPException:
                continue
            target.unlink()
            deleted += 1
        return JSONResponse({"ok": True, "deleted": deleted})

    @app.post("/api/uploaded/rename")
    @state.idle_files
    def rename_uploaded(payload: RenameFilePayload):
        return rename_lora(state.custom_loras_dir, payload)

    @app.post("/api/outputs/rename")
    @state.idle_files
    def rename_output_lora(payload: RenameFilePayload) -> JSONResponse:
        return rename_lora(state.output_dir, payload)

    def rename_lora(folder, payload):
        src = existing_file(folder, payload.old_name, LORA_EXTS)
        raw_new = safe_filename(payload.new_name, fallback="")
        if not raw_new:
            raise HTTPException(status_code=400, detail="新文件名不能为空")
        if not raw_new.lower().endswith(".safetensors"):
            raw_new = f"{raw_new}.safetensors"
        dst = safe_child_path(folder, raw_new)
        if dst == src:
            return JSONResponse({"ok": True, "name": dst.name})
        if dst.exists():
            raise HTTPException(status_code=400, detail=f"已存在同名文件：{dst.name}")
        src.rename(dst)
        return JSONResponse({"ok": True, "name": dst.name})

    @app.post("/api/upload_lora")
    async def upload_lora(request: Request, filename: str = "custom_lora.safetensors") -> JSONResponse:
        safe_name = safe_filename(filename, fallback="custom_lora.safetensors")
        if not safe_name.lower().endswith(".safetensors"):
            raise HTTPException(status_code=400, detail="请上传有效的 .safetensors 格式 LoRA 文件")
        target = safe_child_path(state.custom_loras_dir, safe_name)
        tmp_path = target.with_name(f".{uuid.uuid4().hex}.tmp")
        written = 0
        with state.lock:
            state.uploads += 1
        try:
            with tmp_path.open("xb") as f:
                async for chunk in request.stream():
                    written += len(chunk)
                    if written > MAX_LORA_BYTES:
                        raise HTTPException(413, "LoRA 文件大小不能超过 2 GB")
                    f.write(chunk)
            if not complete(tmp_path, 1024, target.name):
                raise HTTPException(400, "请上传完整的 safetensors 权重文件")
            with state.lock:
                if target.exists():
                    raise HTTPException(409, "已上传同名 LoRA，请换个名称再上传")
                tmp_path.replace(target)
        finally:
            with state.lock:
                state.uploads -= 1
                tmp_path.unlink(missing_ok=True)
        return JSONResponse({"ok": True, "id": f"uploaded:{safe_name}", "size_mb": round(written / (1024 * 1024), 1)})

    @app.delete("/api/loras/{source}/{filename}")
    @state.idle_files
    def delete_lora(source: str, filename: str) -> JSONResponse:
        if source != "uploaded":
            raise HTTPException(status_code=400, detail="仅支持删除手动上传的 LoRA")
        target = existing_file(state.custom_loras_dir, filename, LORA_EXTS)
        target.unlink()
        return JSONResponse({"ok": True})

    @app.post("/api/generate")
    def generate_images(payload: GeneratePayload) -> JSONResponse:
        prompt = (payload.prompt or "").strip()
        if not math.isfinite(payload.lora_strength):
            raise HTTPException(400, "请填写有效的 LoRA 强度")
        if not math.isfinite(payload.guidance_scale) or not math.isfinite(payload.hires_scale):
            raise HTTPException(400, "请填写有效的采样参数")
        if payload.dit_mode not in {"auto", "turbo", "raw"}:
            raise HTTPException(400, "请选择有效的出图底模模式")
        reference = payload.reference
        adapters = payload.loras
        if payload.lora_id and payload.lora_strength and not adapters:
            adapters = [Adapter(id=payload.lora_id)]
        if adapters:
            prompt = with_triggers(prompt, adapters, trained_triggers(state.load_history()))
        if not prompt and not reference:
            raise HTTPException(status_code=400, detail="请输入画面描述（提示词）")
        priority = bool(reference and reference.subject_priority and (prompt or any(a.strength for a in adapters)))
        selected = reference_aspects(reference.aspects, payload.prompt, priority) if reference else []

        with state.files_lock, state.lock:
            if state.busy() or state.download_status["state"] == "running":
                raise HTTPException(409, "已有任务正在运行或停止中，请稍后再试")
            state.gen_status.update(state="running", message="正在准备出图")

        try:
            image_data = reference.decode() if reference else None
            models = state.check_models()
            missing = state.missing_runtime(training=False)
            if missing:
                raise HTTPException(400, f"推理环境不完整，请重新安装：{'、'.join(missing)}")
            hw = state.hardware_info()
            vram_mb = int(hw.get("vram_mb", 24576))
            if not vram_mb:
                raise HTTPException(400, "请确认实例已启用 NVIDIA 显卡")
            low_vram = vram_mb < 30000
            is_turbo = payload.dit_mode == "turbo" or (
                payload.dit_mode == "auto" and models["turbo_bf16"]["exists"]
            )
            dit = models["turbo_bf16" if is_turbo else "dit_bf16"]
            if not models["shared_ready"] or not dit["exists"]:
                raise HTTPException(400, "缺少出图所需的 BF16 模型、文本编码器、分词器或 VAE，请先下载")
            dit_path = dit["path"]
            try:
                w_str, h_str = payload.aspect.lower().split("x", 1)
                width, height = int(w_str), int(h_str)
            except ValueError:
                width, height = 1024, 1024
            width = max(256, min(2048, (width // 16) * 16))
            height = max(256, min(2048, (height // 16) * 16))

            steps = (
                max(1, min(100, payload.steps))
                if payload.steps > 0
                else (DEFAULT_KREA_TURBO_STEPS if is_turbo else DEFAULT_KREA_RAW_STEPS)
            )
            guidance = (
                round(float(payload.guidance_scale), 2)
                if payload.guidance_scale > 0
                else (DEFAULT_KREA_TURBO_CFG if is_turbo else DEFAULT_KREA_RAW_CFG)
            )
            hires_active, hires_scale, hires_steps, hires_start_step = resolve_hires_schedule_params(
                is_turbo=is_turbo,
                enabled=payload.hires_enabled,
                scale=float(payload.hires_scale),
                hires_steps=int(payload.hires_steps),
                hires_start_step=payload.hires_start_step,
            )
            if hires_active and hires_start_step >= hires_steps:
                raise HTTPException(400, "二次采样起始步必须小于二次采样总步数")
            final_w, final_h = (
                hires_target_size(width, height, hires_scale) if hires_active else (width, height)
            )
            num_images = max(1, min(20, int(payload.num_images)))
            lora_strength = max(-2.0, min(3.0, float(payload.lora_strength)))

            cmd = [
                str(state.musubi_python),
                *state.runner("generate"),
                "--dit", dit_path,
                "--vae", models["vae"]["path"],
                "--text_encoder", models["text_encoder"]["path"],
                "--width", str(width),
                "--height", str(height),
                "--steps", str(steps),
                "--guidance_scale", str(guidance),
                "--num-images", str(num_images),
            ]
            if is_turbo:
                cmd.extend(["--mu", "1.15"])
            if payload.negative_prompt.strip() and guidance > 1.0:
                cmd.append(f"--negative_prompt={payload.negative_prompt.strip()}")
            if payload.seed is not None:
                cmd.extend(["--seed", str(payload.seed)])
            if low_vram:
                cmd.extend(["--fp8_scaled", "--blocks_to_swap", "12"])
            # 32 GB 卡也无法同时容纳 26 GB 的 DiT 和 8.9 GB 的文本编码器。
            if vram_mb < 40000:
                cmd.append("--text_encoder_cpu")

            if payload.loras and payload.lora_id:
                raise HTTPException(400, "请只使用一种 LoRA 选择方式")
            lora_path = state.resolve_lora_path(payload.lora_id)
            cmd.extend(state.adapter_args(payload.loras))
            if lora_path:
                cmd.extend(["--lora_weight", str(lora_path), "--lora_multiplier", str(lora_strength)])
            # The worker adds the output directory and final prompt after reference analysis.
        except Exception:
            with state.lock:
                state.gen_status.update(state="idle", message="等待开始出图")
            raise

        with state.lock:
            if state.gen_status["state"] == "stopping":
                state.gen_status.update(state="stopped", message="任务已停止")
                return JSONResponse({"ok": True})
            lora_note = (
                f", LoRA={lora_path.name}"
                if lora_path
                else (f", {len(payload.loras)} 个 LoRA" if payload.loras else "")
            )
            hires_msg = (
                f" → {final_w}x{final_h}（Lanczos {hires_scale:g}×，二次 {hires_steps} 步从第 {hires_start_step} 步开始）"
                if hires_active
                else ""
            )
            hires_log = (
                f", Hires=Lanczos {hires_scale:g}x -> {final_w}x{final_h}, "
                f"二次步数={hires_steps}, 起始步={hires_start_step}"
                if hires_active
                else ", Hires=关"
            )
            state.gen_status = {
                "state": "running",
                "message": f"正在出图（{width}x{height}{hires_msg}, {steps}步, CFG {guidance:g}{lora_note}）...",
                "effective_prompt": prompt,
                "reference_mode": reference.mode if reference else None,
                "reference_strength": reference.strength if reference else None,
                "reference_aspects": selected,
                "subject_priority": priority,
                "steps": steps,
                "guidance_scale": guidance,
                "sampler": "Euler / Simple",
                "base_size": f"{width}×{height}",
                "final_size": f"{final_w}×{final_h}",
                "hires_enabled": hires_active,
                "hires_scale": hires_scale if hires_active else 1.0,
                "hires_steps": hires_steps if hires_active else 0,
                "hires_start_step": hires_start_step if hires_active else 0,
                "logs": [
                    (
                        f"[出图] DiT={Path(dit_path).name}, 采样器=Euler/Simple, "
                        f"首轮={width}x{height}, 步数={steps}, CFG={guidance:g}{hires_log}"
                    )
                ],
            }

        def analyze(path, env):
            nonlocal prompt
            if reference is None:
                raise RuntimeError("参考图参数缺失")
            aspects = ", ".join(REFERENCE_ASPECTS[key] for key in selected)
            analysis_env = env.copy()
            if priority:
                analysis_env["KREA_SUBJECT_PRIORITY"] = "1"
            analyze_cmd = [str(state.musubi_python), *state.runner("describe"), str(path),
                           models["text_encoder"]["path"], aspects, str(reference.strength)]
            with state.lock:
                state.gen_status.update(message="正在用 Qwen3-VL 分析参考图…")
                process = state.launch("gen", analyze_cmd, analysis_env)
            if process is None:
                return
            try:
                output, _ = process.communicate()
            finally:
                _terminate_proc(process)
                with state.lock:
                    state.gen_proc = None
            marker = "[KREA-CAPTION] "
            caption = next((line.removeprefix(marker) for line in output.splitlines() if line.startswith(marker)), "")
            with state.lock:
                if state.gen_status["state"] != "running":
                    return
                if process.returncode or not caption:
                    state.gen_status["logs"].extend(output.splitlines()[-12:])
                    raise RuntimeError("参考图分析失败，请检查 Qwen3-VL 视觉权重和显存")
                if priority:
                    caption = filter_caption(caption, selected, payload.prompt)
                prompt = ", ".join(filter(None, (prompt, caption)))
                if not prompt:
                    raise RuntimeError("未得到可用的参考描述，请补充画面描述")
                state.gen_status.update(reference_caption=caption, effective_prompt=prompt,
                                        message="参考图已分析，正在生成图片…")
                state.gen_status["logs"].append(f"[参考] {reference.mode} {reference.strength}% · {caption}")

        def _gen_worker() -> None:
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            env["HF_HUB_OFFLINE"] = "1"
            env["PYTHONPATH"] = str(state.musubi_dir / "src")
            proc: subprocess.Popen | None = None
            for key in (
                "KREA_REFERENCE",
                "KREA_SUBJECT_PRIORITY",
                "KREA_HIRES_SCALE",
                "KREA_HIRES_STEPS",
                "KREA_HIRES_START_STEP",
            ):
                env.pop(key, None)
            staging = None
            try:
                staging = tempfile.TemporaryDirectory(prefix=".generating-", dir=state.gen_output_dir)
                if reference:
                    if image_data is None:
                        raise RuntimeError("参考图尚未解码")
                    path = Path(staging.name) / "input.jpg"
                    path.write_bytes(image_data)
                    if selected:
                        analyze(path, env)
                    if reference.mode == "deep":
                        env.update(KREA_REFERENCE=str(path), KREA_STRENGTH=str(reference.strength),
                                   KREA_SUBJECT_PRIORITY="1" if priority else "0")
                if hires_active:
                    env.update(
                        KREA_HIRES_SCALE=str(hires_scale),
                        KREA_HIRES_STEPS=str(hires_steps),
                        KREA_HIRES_START_STEP=str(hires_start_step),
                    )
                if "--text_encoder_cpu" in cmd:
                    env["OMP_NUM_THREADS"] = str(min(6, os.cpu_count() or 1))
                cmd.extend(["--save_path", staging.name, "--", prompt])
                proc = state.launch("gen", cmd, env)
                if proc is None:
                    return
                assert proc.stdout is not None
                for line in proc.stdout:
                    clean = line.rstrip("\n")
                    if clean:
                        with state.lock:
                            state.gen_status["logs"].append(clean)
                            state.gen_status["logs"] = state.gen_status["logs"][-200:]
                rc = proc.wait()
                if rc == 0:
                    for image, _ in listed_files(Path(staging.name), {".png"}):
                        target = safe_child_path(state.gen_output_dir, image.name)
                        publish_image(image, target, prompt,
                                      negative=payload.negative_prompt.strip() if guidance > 1 else "",
                                      caption=state.gen_status.get("reference_caption", ""))
                with state.lock:
                    if state.gen_status["state"] != "running":
                        return
                    if rc == 0:
                        state.gen_status["state"] = "done"
                        state.gen_status["message"] = "🎨 出图完成！点击下方图片可放大或下载"
                    else:
                        state.gen_status["state"] = "error"
                        state.gen_status["message"] = f"出图失败 (exit={rc})，请查看日志"
            except Exception as exc:
                logger.exception("后台任务异常")
                _terminate_proc(proc)
                with state.lock:
                    if state.gen_status["state"] != "running":
                        return
                    state.gen_status["state"] = "error"
                    state.gen_status["message"] = f"出图异常: {exc}"
            finally:
                if staging:
                    staging.cleanup()
                if proc and proc.stdout:
                    with suppress(OSError):
                        proc.stdout.close()
                with state.lock:
                    if state.gen_proc is proc:
                        state.gen_proc = None

        state.run_worker("gen", _gen_worker)
        return JSONResponse({"ok": True})

    @app.post("/api/stop_generate")
    def stop_generate() -> JSONResponse:
        return state.stop("gen")

    @app.get("/api/gen_images/{filename}/prompt")
    def get_gen_prompt(filename: str) -> JSONResponse:
        with state.files_lock:
            target = existing_file(state.gen_output_dir, filename, ALLOWED_IMG_EXTS)
            record = read_prompt(target)
        return JSONResponse(record, headers={"Cache-Control": "no-store"})

    @app.get("/api/gen_images/{filename}")
    def get_gen_image(filename: str) -> FileResponse:
        target = existing_file(state.gen_output_dir, filename, ALLOWED_IMG_EXTS)
        return FileResponse(target)

    @app.get("/api/download_gen_image/{filename}")
    def download_gen_image(filename: str, start: int | None = None, version: str = ""):
        target = existing_file(state.gen_output_dir, filename, ALLOWED_IMG_EXTS)
        return downloadable(target, start, version)

    @app.delete("/api/gen_images/{filename}")
    @state.idle_files
    def delete_gen_image(filename: str) -> JSONResponse:
        target = existing_file(state.gen_output_dir, filename, ALLOWED_IMG_EXTS)
        remove_image(target)
        return JSONResponse({"ok": True, "deleted": 1})

    @app.post("/api/gen_images/zip")
    def download_archive(payload: BatchDeletePayload):
        if not payload.filenames:
            raise HTTPException(400, "请选择图片")
        stream = tempfile.TemporaryFile()  # noqa: SIM115 - streamed until the response ends
        try:
            with state.files_lock, zipfile.ZipFile(stream, "w") as archive:
                for name in dict.fromkeys(payload.filenames):
                    archive.write(existing_file(state.gen_output_dir, name, ALLOWED_IMG_EXTS), name)
            size = stream.tell()
            stream.seek(0)
            return StreamingResponse(iter(lambda: stream.read(1024**2), b""), media_type="application/zip",
                                     headers={"Content-Length": str(size), "Content-Disposition":
                                              'attachment; filename="Krea2-images.zip"'},
                                     background=BackgroundTask(stream.close))
        except Exception:
            stream.close()
            raise

    @app.post("/api/gen_images/batch_delete")
    @state.idle_files
    def batch_delete_gen_images(payload: BatchDeletePayload) -> JSONResponse:
        deleted = 0
        for name in payload.filenames:
            try:
                target = existing_file(state.gen_output_dir, name, ALLOWED_IMG_EXTS)
            except HTTPException:
                continue
            remove_image(target)
            deleted += 1
        return JSONResponse({"ok": True, "deleted": deleted})

    @app.post("/api/gen_images/rename")
    @state.idle_files
    def rename_gen_image(payload: RenameFilePayload) -> JSONResponse:
        src = existing_file(state.gen_output_dir, payload.old_name, ALLOWED_IMG_EXTS)
        raw_new = safe_filename(payload.new_name, fallback="")
        if not raw_new:
            raise HTTPException(status_code=400, detail="新文件名不能为空")
        if Path(raw_new).suffix.lower() in ALLOWED_IMG_EXTS:
            raw_new = Path(raw_new).stem
        raw_new += src.suffix
        dst = safe_child_path(state.gen_output_dir, raw_new)
        if dst == src:
            return JSONResponse({"ok": True, "name": dst.name})
        if dst.exists():
            raise HTTPException(status_code=400, detail=f"已存在同名图片：{dst.name}")
        try:
            rename_image(src, dst)
        except FileExistsError:
            raise HTTPException(409, "存在同名提示词记录，请换一个文件名") from None
        return JSONResponse({"ok": True, "name": dst.name})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="出图工作台")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=6006)
    parser.add_argument("--alias-port", type=int, help="兼容旧 SSH 转发的本机端口")
    parser.add_argument("--repo-root", default=os.environ.get("LORA_NEXT_ROOT", str(Path.home() / "lora-scripts-next")))
    args = parser.parse_args()
    app = create_app(Path(args.repo_root))
    if args.alias_port is None:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
        return

    # 同一个 AppState 管理两个入口，避免重复启动训练任务。
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning"))
    with socket.create_server((args.host, args.port)) as primary, socket.create_server(("127.0.0.1", args.alias_port)) as alias:
        server.run(sockets=[primary, alias])


if __name__ == "__main__":
    main()
