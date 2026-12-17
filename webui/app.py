#!/usr/bin/env python3
"""Krea 2 LoRA 小白一键训练 WebUI 后端服务 (FastAPI, 零额外构建依赖)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel
import uvicorn


UI_DIR = Path(__file__).resolve().parent
ALLOWED_IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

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

    def hardware_info(self) -> dict[str, Any]:
        hw_file = self.repo_root / "config" / "krea2_hardware.json"
        if hw_file.is_file():
            try:
                return json.loads(hw_file.read_text(encoding="utf-8"))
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
        te = d / "qwen3_vl_4b.safetensors"
        vae = d / "qwen_image_vae.safetensors"
        tok_dir = d / "qwen3-vl-tokenizer"
        tok_ok = (tok_dir / "tokenizer.json").is_file() and (tok_dir / "tokenizer_config.json").is_file()

        def file_info(p: Path, min_mb: int = 1) -> dict[str, Any]:
            ok = p.is_file() and p.stat().st_size >= min_mb * 1024 * 1024
            size_gb = round(p.stat().st_size / (1024**3), 2) if p.is_file() else 0.0
            return {"exists": ok, "size_gb": size_gb, "path": str(p)}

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
            "text_encoder": te_info,
            "vae": vae_info,
            "tokenizer_ready": tok_ok,
        }

    def sanitize_name(self, name: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_\-\u4e00-\u9fff]+", "_", (name or "").strip()).strip("_")
        return cleaned or "my_krea2_lora"

    def project_img_dir(self, project: str) -> Path:
        p = self.datasets_root / self.sanitize_name(project) / "img"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def list_images(self, project: str) -> list[dict[str, str]]:
        img_dir = self.project_img_dir(project)
        items = []
        for f in sorted(img_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in ALLOWED_IMG_EXTS:
                txt = f.with_suffix(".txt")
                caption = txt.read_text(encoding="utf-8").strip() if txt.is_file() else ""
                items.append({
                    "name": f.name,
                    "caption": caption,
                    "url": f"/api/images/{self.sanitize_name(project)}/{f.name}",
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
        safe_name = Path(name).name
        if source == "output":
            p = self.output_dir / safe_name
        elif source == "uploaded":
            p = self.custom_loras_dir / safe_name
        else:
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
    app = FastAPI(title="Krea 2 LoRA 小白训练助手")
    state = AppState(repo_root)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = UI_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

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
        with state.lock:
            if state.download_proc and state.download_proc.poll() is None:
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
            cmd = ["bash", str(script), payload.variant, "1" if payload.include_turbo else "0"]
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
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

        threading.Thread(target=_worker, daemon=True).start()
        return JSONResponse({"ok": True})

    @app.post("/api/upload_images")
    def upload_images(payload: UploadPayload) -> JSONResponse:
        img_dir = state.project_img_dir(payload.project)
        saved = 0
        trigger = payload.trigger_word.strip()
        for item in payload.files:
            raw_name = Path(item.get("name", "image.png")).name
            ext = Path(raw_name).suffix.lower()
            if ext not in ALLOWED_IMG_EXTS:
                continue
            data_url = item.get("data_url", "")
            if "," not in data_url:
                continue
            b64_part = data_url.split(",", 1)[1]
            img_bytes = base64.b64decode(b64_part)
            target = img_dir / raw_name
            target.write_bytes(img_bytes)
            txt = target.with_suffix(".txt")
            if not txt.is_file():
                txt.write_text(trigger or "high quality photo", encoding="utf-8")
            saved += 1
        return JSONResponse({"ok": True, "saved": saved, "images": state.list_images(payload.project)})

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
                    old = txt.read_text(encoding="utf-8").strip()
                    if trigger not in old:
                        txt.write_text(f"{trigger}, {old}" if old else trigger, encoding="utf-8")
                        updated += 1
        return JSONResponse({"ok": True, "updated": updated, "images": state.list_images(payload.project)})

    @app.post("/api/captions/single")
    def single_caption(payload: SingleCaptionPayload) -> JSONResponse:
        img_dir = state.project_img_dir(payload.project)
        target = img_dir / Path(payload.filename).name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在")
        target.with_suffix(".txt").write_text(payload.caption.strip(), encoding="utf-8")
        return JSONResponse({"ok": True})

    @app.get("/api/images/{project}/{filename}")
    def get_image(project: str, filename: str) -> FileResponse:
        target = state.project_img_dir(project) / Path(filename).name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在")
        return FileResponse(target)

    @app.delete("/api/images/{project}/{filename}")
    def delete_image(project: str, filename: str) -> JSONResponse:
        target = state.project_img_dir(project) / Path(filename).name
        if target.is_file():
            target.unlink()
        txt = target.with_suffix(".txt")
        if txt.is_file():
            txt.unlink()
        return JSONResponse({"ok": True})

    @app.post("/api/start_train")
    def start_train(payload: TrainPayload) -> JSONResponse:
        with state.lock:
            if state.train_proc and state.train_proc.poll() is None:
                raise HTTPException(status_code=400, detail="已有训练任务正在运行，请先停止")

        models = state.check_models()
        if not models["ready"]:
            raise HTTPException(status_code=400, detail="Krea 2 模型尚未下载完整，请先点击上方【一键下载模型】")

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
image_directory = "{img_dir}"
cache_directory = "{cache_dir}"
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
                    *(["--fp8_base", "--fp8_scaled"] if use_fp8 else []),
                    *(["--blocks_to_swap", str(blocks_to_swap)] if blocks_to_swap > 0 else []),
                ],
            ),
        ]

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
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
        return JSONResponse({"ok": True})

    @app.get("/api/download_lora/{filename}")
    def download_lora(filename: str) -> FileResponse:
        target = state.output_dir / Path(filename).name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="文件不存在")
        return FileResponse(target, filename=target.name, media_type="application/octet-stream")

    @app.post("/api/upload_lora")
    async def upload_lora(request: Request, filename: str = "custom_lora.safetensors") -> JSONResponse:
        safe_name = Path(filename).name
        if not safe_name.lower().endswith(".safetensors"):
            raise HTTPException(status_code=400, detail="请上传 .safetensors 格式的 LoRA 文件")
        target = state.custom_loras_dir / safe_name
        written = 0
        with target.open("wb") as f:
            async for chunk in request.stream():
                if chunk:
                    f.write(chunk)
                    written += len(chunk)
        if written < 1024:
            target.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="上传的文件为空或已损坏")
        return JSONResponse({"ok": True, "id": f"uploaded:{safe_name}", "size_mb": round(written / (1024 * 1024), 1)})

    @app.delete("/api/loras/{source}/{filename}")
    def delete_lora(source: str, filename: str) -> JSONResponse:
        if source != "uploaded":
            raise HTTPException(status_code=400, detail="仅支持删除手动上传的 LoRA")
        target = state.custom_loras_dir / Path(filename).name
        if target.is_file():
            target.unlink()
        return JSONResponse({"ok": True})

    @app.post("/api/generate")
    def generate_images(payload: GeneratePayload) -> JSONResponse:
        prompt = (payload.prompt or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="请输入画面描述（提示词）")

        with state.lock:
            if state.gen_proc and state.gen_proc.poll() is None:
                raise HTTPException(status_code=400, detail="正在出图中，请稍等片刻")
            if state.train_proc and state.train_proc.poll() is None:
                raise HTTPException(status_code=400, detail="当前正在训练 LoRA，请等训练完成后再出图")

        models = state.check_models()
        if not models["ready"]:
            raise HTTPException(status_code=400, detail="Krea 2 底模尚未下载完整，请先点击上方【一键极速下载缺失模型】")

        if not state.musubi_python.is_file():
            raise HTTPException(status_code=500, detail=f"未找到推理环境: {state.musubi_python}")

        # 选择 DiT (支持 Turbo 与 Raw)
        turbo_bf16 = state.models_dir / "krea2_turbo_bf16.safetensors"
        turbo_fp8 = state.models_dir / "krea2_turbo_fp8_scaled.safetensors"
        hw = state.hardware_info()
        low_vram = int(hw.get("vram_mb", 24576)) < 30000

        is_turbo = False
        if payload.dit_mode == "turbo" and (turbo_bf16.is_file() or turbo_fp8.is_file()):
            dit_path = str(turbo_fp8 if (low_vram and turbo_fp8.is_file()) or not turbo_bf16.is_file() else turbo_bf16)
            is_turbo = True
        elif payload.dit_mode == "auto" and (turbo_bf16.is_file() or turbo_fp8.is_file()):
            dit_path = str(turbo_fp8 if (low_vram and turbo_fp8.is_file()) or not turbo_bf16.is_file() else turbo_bf16)
            is_turbo = True
        else:
            dit_path = models["dit_fp8"]["path"] if (low_vram and models["dit_fp8"]["exists"]) or not models["dit_bf16"]["exists"] else models["dit_bf16"]["path"]

        try:
            w_str, h_str = payload.aspect.lower().split("x", 1)
            width, height = int(w_str), int(h_str)
        except Exception:
            width, height = 1024, 1024

        steps = payload.steps if payload.steps > 0 else (8 if is_turbo else 24)
        guidance = 1.0 if is_turbo else 4.5
        num_images = max(1, min(4, int(payload.num_images)))

        gen_script = state.musubi_dir / "src" / "musubi_tuner" / "krea2_generate_image.py"
        cmd = [
            str(state.musubi_python),
            str(gen_script),
            prompt,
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
        if low_vram or "fp8" in Path(dit_path).name:
            cmd.append("--fp8_scaled")
        if low_vram:
            cmd.extend(["--blocks_to_swap", "12", "--text_encoder_cpu"])

        lora_path = state.resolve_lora_path(payload.lora_id)
        if lora_path:
            cmd.extend(["--lora_weight", str(lora_path), "--lora_multiplier", str(payload.lora_strength)])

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

        threading.Thread(target=_gen_worker, daemon=True).start()
        return JSONResponse({"ok": True})

    @app.post("/api/stop_generate")
    def stop_generate() -> JSONResponse:
        with state.lock:
            state.gen_status["state"] = "stopped"
            state.gen_status["message"] = "已停止出图"
            proc = state.gen_proc
        if proc and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
        return JSONResponse({"ok": True})

    @app.get("/api/gen_images/{filename}")
    def get_gen_image(filename: str) -> FileResponse:
        target = state.gen_output_dir / Path(filename).name
        if not target.is_file():
            raise HTTPException(status_code=404, detail="图片不存在")
        return FileResponse(target)

    @app.get("/api/download_gen_image/{filename}")
    def download_gen_image(filename: str) -> FileResponse:
        target = state.gen_output_dir / Path(filename).name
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
