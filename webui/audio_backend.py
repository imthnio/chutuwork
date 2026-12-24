"""GPT-SoVITS Voice Studio backend.

Four neural runtimes live in isolated virtual environments under
``extensions/audio-studio`` and are always launched as subprocesses, so their
PyTorch / Transformers versions can never disturb Krea 2, Musubi or the WebUI:

* GPT-SoVITS v2 — primary zero-shot cloning TTS (``sovits_worker.py``).
* Qwen3-TTS — optional zero-shot cloning TTS (``qwen_worker.py``).
* VoxCPM2 — optional multilingual cloning TTS.
* RVC — timbre conversion with self-trained voices.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import wave
from contextlib import suppress
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

if __package__:
    from .audio_setup import (
        QWEN_COMMIT,
        QWEN_DEFAULT_MODEL,
        QWEN_MODELS,
        RVC_COMMIT,
        SOVITS_COMMIT,
        SOVITS_VERSION,
        VOXCPM_MODEL_ID,
        default_model_dir,
        qwen_model_dir,
        qwen_model_ready,
        qwen_python,
        qwen_runtime_ready,
        rvc_assets_ready,
        rvc_dir,
        rvc_python,
        rvc_runtime_ready,
        sovits_assets_ready,
        sovits_dir,
        sovits_python,
        sovits_runtime_ready,
        studio_dir,
        tts_model_ready,
        tts_python,
        tts_runtime_ready,
    )
    from .gem_backend import checked
else:
    from audio_setup import (
        QWEN_COMMIT,
        QWEN_DEFAULT_MODEL,
        QWEN_MODELS,
        RVC_COMMIT,
        SOVITS_COMMIT,
        SOVITS_VERSION,
        VOXCPM_MODEL_ID,
        default_model_dir,
        qwen_model_dir,
        qwen_model_ready,
        qwen_python,
        qwen_runtime_ready,
        rvc_assets_ready,
        rvc_dir,
        rvc_python,
        rvc_runtime_ready,
        sovits_assets_ready,
        sovits_dir,
        sovits_python,
        sovits_runtime_ready,
        studio_dir,
        tts_model_ready,
        tts_python,
        tts_runtime_ready,
    )
    from gem_backend import checked

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".mp4", ".ogg", ".opus", ".webm", ".aac"}
REF_ID = re.compile(r"ref-[0-9a-f]{16}")
VOICE_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,47}")
OUTPUT = re.compile(r"(?:tts|vc)-[0-9a-f]{16}\.wav")
PROGRESS = re.compile(r"^AUDIO:(\d{1,3}):(.*)$")
PROGRESS_EST = re.compile(r"^AUDIO_EST:(\d+)$")
UV_DOWNLOAD = re.compile(r"^\s*Downloading\s+(\S+)\s+\(([0-9]+(?:\.[0-9]+)?)\s*([KMG]?i?B)\)", re.IGNORECASE)

REF_LIMIT = 100 * 1024**2
REF_QUOTA = 1024 * 1024**2
MAX_REFS = 8
MAX_REF_SECONDS = 600
MIN_REF_SECONDS = 0.2
TTS_MAX_REF_SECONDS = 45
TTS_MAX_TEXT = 3000
VOICE_MODEL_LIMIT = 600 * 1024**2
VOICE_INDEX_LIMIT = 600 * 1024**2
LOG_LINES = 80

SOVITS_LANGUAGES = ("auto", "auto_yue", "en", "zh", "ja", "yue", "ko", "all_zh", "all_ja", "all_yue", "all_ko")
QWEN_LANGUAGES = ("auto", "zh", "en", "ja", "ko", "de", "fr", "ru", "pt", "es", "it")


class AudioJobError(RuntimeError):
    """An expected, user-readable job failure."""


class TTSJob(BaseModel):
    engine: Literal["voxcpm", "sovits", "qwen"] = "voxcpm"
    qwen_model: Literal["0.6B", "1.7B"] = "0.6B"
    text: str = Field(..., min_length=1, max_length=TTS_MAX_TEXT)
    refs: list[str] = Field(..., min_length=1, max_length=MAX_REFS)
    steps: int = Field(10, ge=4, le=30)
    cfg: float = Field(2.0, ge=1.0, le=3.0, allow_inf_nan=False)
    # GPT-SoVITS-only controls. ``ref_text`` is the transcript of the FIRST
    # selected reference clip; when empty upstream runs in text-free mode.
    ref_text: str = Field("", max_length=600)
    text_lang: str = "auto"
    prompt_lang: str = "auto"
    speed_factor: float = Field(1.0, ge=0.5, le=2.0, allow_inf_nan=False)
    temperature: float = Field(1.0, ge=0.1, le=2.0, allow_inf_nan=False)
    top_k: int = Field(15, ge=1, le=100)
    repetition_penalty: float = Field(1.35, ge=1.0, le=2.0, allow_inf_nan=False)
    seed: int = Field(-1, ge=-1, le=2_147_483_647)


class VCJob(BaseModel):
    input: str = Field(..., min_length=1, max_length=64)
    voice: str = Field(..., min_length=1, max_length=48)
    pitch: int = Field(0, ge=-24, le=24)
    f0_method: Literal["rmvpe", "pm"] = "rmvpe"
    index_rate: float = Field(0.75, ge=0, le=1, allow_inf_nan=False)
    rms_mix_rate: float = Field(1.0, ge=0, le=1, allow_inf_nan=False)
    protect: float = Field(0.33, ge=0, le=0.5, allow_inf_nan=False)
    resample_sr: int = Field(0, ge=0, le=48000)
    speaker_id: int | None = Field(None, ge=0, le=1024)


class RefRename(BaseModel):
    name: str = Field(..., min_length=1, max_length=180)


class InstallEnginesJob(BaseModel):
    engines: list[Literal["sovits", "qwen", "voxcpm", "rvc"]] | None = None


class VoiceTrainJob(BaseModel):
    name: str = Field(..., min_length=1, max_length=60)
    refs: list[str] = Field(..., min_length=1, max_length=MAX_REFS)
    sr: Literal["40k", "48k"] = "40k"
    epochs: int = Field(60, ge=5, le=500)
    batch_size: int = Field(8, ge=1, le=32)
    save_every: int = Field(20, ge=1, le=500)
    f0_method: Literal["rmvpe", "pm"] = "rmvpe"
    cache_gpu: bool = True


# ---------------------------------------------------------------------------
# Small path / metadata helpers
# ---------------------------------------------------------------------------

def refs_dir(root: Path) -> Path:
    return root / "config" / "audio-refs"


def voices_dir(root: Path) -> Path:
    return root / "audio_voices"


def outputs_dir(root: Path) -> Path:
    return root / "output_audio"


def temp_dir(root: Path) -> Path:
    return root / "config" / "audio-tmp"


def _ensure_dir(path: Path, label: str = "语音数据目录") -> Path:
    if path.is_symlink():
        raise HTTPException(409, f"{label}不能是链接，请先检查工作台目录")
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise HTTPException(409, f"{label}不可用，请检查工作台目录权限")
    return path


def _safe_display_name(raw: str, fallback: str) -> str:
    name = Path((raw or "").replace("\\", "/")).name.strip()
    name = re.sub(r"[\x00-\x1f\x7f<>:\"|?*]+", "_", name).strip(". ")
    if len(name) > 180:
        suffix = Path(name).suffix[:16]
        name = name[: 180 - len(suffix)] + suffix
    return name or fallback


def _atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _ffmpeg_bin() -> str | None:
    configured = os.getenv("AUDIO_FFMPEG")
    return shutil.which(configured or "ffmpeg")


def _ffprobe_bin() -> str | None:
    configured = os.getenv("AUDIO_FFPROBE")
    return shutil.which(configured or "ffprobe")


def _wav_duration(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as reader:
            rate = reader.getframerate()
            return reader.getnframes() / rate if rate > 0 else None
    except (wave.Error, EOFError, OSError):
        return None


def _wav_rate(path: Path) -> int | None:
    try:
        with wave.open(str(path), "rb") as reader:
            rate = reader.getframerate()
            return rate if rate > 0 else None
    except (wave.Error, EOFError, OSError):
        return None


def _probe_duration(path: Path) -> float | None:
    duration = _wav_duration(path)
    if duration is not None and math.isfinite(duration) and duration >= 0:
        return duration
    probe = _ffprobe_bin()
    if not probe:
        return None
    try:
        result = subprocess.run(
            [probe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True, text=True, timeout=20, check=False,
        )
        if result.returncode:
            return None
        value = float(result.stdout.strip())
        return value if math.isfinite(value) and value >= 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _audio_magic_ok(head: bytes, ext: str) -> bool:
    if ext == ".wav":
        return len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE"
    if ext == ".flac":
        return head[:4] == b"fLaC"
    if ext in {".ogg", ".opus"}:
        return head[:4] == b"OggS"
    if ext == ".mp3":
        return head[:3] == b"ID3" or (len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0)
    if ext in {".m4a", ".mp4"}:
        return len(head) >= 12 and head[4:8] == b"ftyp"
    if ext == ".webm":
        return head[:4] == bytes.fromhex("1a45dfa3")
    if ext == ".aac":
        return len(head) >= 2 and head[0] == 0xFF and head[1] & 0xF6 == 0xF0
    return False


def _mime_for_ext(ext: str) -> str:
    return {
        ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac",
        ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".ogg": "audio/ogg",
        ".opus": "audio/ogg", ".webm": "audio/webm", ".aac": "audio/aac",
    }.get(ext, "application/octet-stream")


def _upload_duration(path: Path, ext: str) -> float | None:
    duration = _wav_duration(path) if ext == ".wav" else None
    probe = _ffprobe_bin()
    if duration is None and probe:
        try:
            result = subprocess.run(
                [probe, "-v", "error", "-select_streams", "a:0", "-show_entries",
                 "stream=index:format=duration", "-of", "json", str(path)],
                capture_output=True, text=True, timeout=20, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            raise HTTPException(422, "无法读取音频时长，请检查音频文件") from None
        if result.returncode:
            raise HTTPException(422, "音频文件损坏或无法解码")
        try:
            report = json.loads(result.stdout)
            if not report.get("streams"):
                raise HTTPException(422, "文件中没有音轨")
            duration = float(report["format"]["duration"])
        except (ValueError, KeyError, TypeError):
            raise HTTPException(422, "无法读取音频时长，请检查音频文件") from None
    if duration is None:
        raise HTTPException(422, "无法确认音频时长，请安装 ffprobe 或上传有效的 PCM WAV")
    if not math.isfinite(duration) or duration < MIN_REF_SECONDS:
        raise HTTPException(422, "音频太短，请上传至少 0.2 秒的清晰人声")
    if duration > MAX_REF_SECONDS:
        raise HTTPException(422, "单段音频最长 10 分钟，请剪辑后再上传")
    return duration


def _metadata(path: Path) -> dict:
    def finite_or_none(raw: str) -> float | None:
        value = float(raw)
        return value if math.isfinite(value) else None

    try:
        if path.is_file() and not path.is_symlink():
            value = json.loads(path.read_text(encoding="utf-8"),
                               parse_constant=finite_or_none, parse_float=finite_or_none)
            if isinstance(value, dict):
                return value
    except (OSError, ValueError, RecursionError):
        pass
    return {}


def _created(meta: dict, fallback: float = 0) -> float:
    try:
        value = float(meta.get("created") or fallback)
        return value if math.isfinite(value) else fallback
    except (TypeError, ValueError, OverflowError):
        return fallback


def _public_ref(meta: dict) -> dict:
    return {
        "id": meta["id"], "name": meta["name"], "ext": meta["ext"], "size": meta["size"],
        "duration": meta.get("duration"), "created": meta.get("created", 0),
        "url": f"/api/audio/refs/{meta['id']}",
    }


def _list_refs(root: Path) -> list[dict]:
    folder = refs_dir(root)
    if folder.is_symlink() or not folder.is_dir():
        return []
    items: list[dict] = []
    for meta_file in folder.glob("ref-*.json"):
        ref_id = meta_file.stem
        if not REF_ID.fullmatch(ref_id) or meta_file.is_symlink() or not meta_file.is_file():
            continue
        meta = _metadata(meta_file)
        ext = str(meta.get("ext", "")).lower()
        path = folder / f"{ref_id}{ext}"
        if ext not in AUDIO_EXTS or path.is_symlink() or not path.is_file():
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        items.append({
            "id": ref_id, "name": str(meta.get("name") or f"{ref_id}{ext}"), "ext": ext,
            "size": size, "duration": meta.get("duration"), "created": _created(meta),
        })
    items.sort(key=lambda item: (item["created"], item["id"]))
    return items


def _ref_record(root: Path, ref_id: str) -> tuple[dict, Path]:
    if not isinstance(ref_id, str) or not REF_ID.fullmatch(ref_id):
        raise HTTPException(404, "参考音频不存在，请重新上传")
    folder = refs_dir(root)
    if folder.is_symlink():
        raise HTTPException(409, "参考音频目录不能是链接")
    meta_file = folder / f"{ref_id}.json"
    if meta_file.is_symlink() or not meta_file.is_file():
        raise HTTPException(404, "参考音频不存在，请重新上传")
    meta = _metadata(meta_file)
    if not meta:
        raise HTTPException(404, "参考音频记录损坏，请重新上传")
    meta["name"] = str(meta.get("name") or ref_id)
    ext = str(meta.get("ext", "")).lower()
    path = folder / f"{ref_id}{ext}"
    if ext not in AUDIO_EXTS or path.is_symlink() or not path.is_file():
        raise HTTPException(404, "参考音频不存在，请重新上传")
    meta["id"], meta["ext"], meta["size"] = ref_id, ext, path.stat().st_size
    return meta, path


def _voice_record(root: Path, voice_id: str) -> dict:
    if not isinstance(voice_id, str) or not VOICE_ID.fullmatch(voice_id):
        raise HTTPException(404, "音色不存在，请重新上传")
    folder = voices_dir(root)
    if folder.is_symlink():
        raise HTTPException(409, "音色目录不能是链接")
    directory = folder / voice_id
    if directory.is_symlink() or not directory.is_dir():
        raise HTTPException(404, "音色不存在，请重新上传")
    model = directory / "model.pth"
    if model.is_symlink() or not model.is_file():
        raise HTTPException(404, "音色模型不存在，请重新上传")
    meta_file = directory / "voice.json"
    meta = _metadata(meta_file)
    index = directory / "index.index"
    has_index = index.is_file() and not index.is_symlink()
    return {
        "id": voice_id, "name": str(meta.get("name") or voice_id), "path": directory,
        "model": model, "index": index if has_index else None, "has_index": has_index,
        "created": _created(meta, model.stat().st_mtime),
        "size": model.stat().st_size, "index_size": index.stat().st_size if has_index else 0,
        "index_name": meta.get("index_name") or ("index.index" if has_index else ""),
    }


def _public_voice(info: dict) -> dict:
    return {
        "id": info["id"], "name": info["name"], "has_index": info["has_index"],
        "size": info["size"], "index_size": info["index_size"], "index_name": info["index_name"],
        "created": info["created"],
    }


def _list_voices(root: Path) -> list[dict]:
    folder = voices_dir(root)
    if folder.is_symlink() or not folder.is_dir():
        return []
    items = []
    for child in folder.iterdir():
        if not VOICE_ID.fullmatch(child.name):
            continue
        try:
            items.append(_public_voice(_voice_record(root, child.name)))
        except (HTTPException, OSError):
            continue
    items.sort(key=lambda item: item["created"], reverse=True)
    return items


def _unique_voice_id(folder: Path, stem: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9_-]+", "-", stem).strip("-_").lower()[:32] or "voice"
    if not base[0].isalnum():
        base = "voice-" + base
    base = base[:48]
    candidate = base
    number = 2
    while (folder / candidate).exists() or (folder / candidate).is_symlink():
        suffix = f"-{number}"
        candidate = base[: 48 - len(suffix)] + suffix
        number += 1
    return candidate


def _remove_tree_safe(directory: Path) -> None:
    if directory.is_symlink():
        raise HTTPException(409, "音色目录不能是链接")
    children = list(directory.iterdir())
    for path in children:
        if (path.name not in {"model.pth", "index.index", "voice.json"}
                or path.is_symlink() or not path.is_file()):
            raise HTTPException(409, "音色目录中包含链接或未知文件，请先检查文件")
    for path in children:
        path.unlink()
    directory.rmdir()


def _public_output(meta: dict) -> dict:
    name = meta["name"]
    return dict(
        meta,
        url=f"/api/audio/outputs/{name}",
        download=f"/api/audio/outputs/{name}?download=1",
    )


def _list_outputs(root: Path) -> list[dict]:
    folder = outputs_dir(root)
    if folder.is_symlink() or not folder.is_dir():
        return []
    items = []
    for path in folder.iterdir():
        if not OUTPUT.fullmatch(path.name) or path.is_symlink() or not path.is_file():
            continue
        meta_path = path.with_suffix(".json")
        meta = _metadata(meta_path)
        meta["name"] = path.name
        meta.setdefault("kind", "tts" if path.name.startswith("tts-") else "vc")
        meta.setdefault("title", meta.get("text", "克隆语音") if meta["kind"] == "tts" else f"{meta.get('voice_name', 'RVC')} · 音色转换")
        try:
            stat = path.stat()
        except OSError:
            continue
        meta["created"] = _created(meta, stat.st_mtime)
        if meta.get("duration") is None:
            meta["duration"] = _wav_duration(path)
        meta["size"] = stat.st_size
        items.append(_public_output(meta))
    items.sort(key=lambda item: float(item.get("created") or 0), reverse=True)
    return items


def _runtime_status(root: Path) -> dict:
    work = studio_dir(root)
    ffmpeg = bool(_ffmpeg_bin())
    tts_runtime = tts_runtime_ready(work)
    rvc_runtime = rvc_runtime_ready(work)
    rvc_assets = rvc_assets_ready(work)
    sovits_runtime = sovits_runtime_ready(work)
    sovits_assets = sovits_assets_ready(work) if sovits_runtime else False
    qwen_runtime = qwen_runtime_ready(work)
    qwen_models = {tag: qwen_model_ready(work, tag) for tag in QWEN_MODELS}
    model_dir = default_model_dir(work)
    tts_model = tts_model_ready(model_dir)
    tts_ready = tts_runtime and ffmpeg
    rvc_ready = rvc_runtime and rvc_assets and ffmpeg
    sovits_ready = sovits_runtime and sovits_assets and ffmpeg
    voxcpm_ready = tts_ready and tts_model
    qwen_ready = qwen_runtime and ffmpeg and qwen_models.get(QWEN_DEFAULT_MODEL, False)
    all_ready = voxcpm_ready and rvc_ready and sovits_ready and qwen_ready
    return {
        "ffmpeg": ffmpeg, "tts_runtime": tts_runtime, "tts_model": tts_model,
        "tts_ready": tts_ready, "rvc_runtime": rvc_runtime, "rvc_assets": rvc_assets,
        "rvc_ready": rvc_ready, "sovits_runtime": sovits_runtime, "sovits_assets": sovits_assets,
        "sovits_ready": sovits_ready, "sovits_model": SOVITS_VERSION,
        "qwen_runtime": qwen_runtime, "qwen_models": qwen_models, "qwen_ready": qwen_ready,
        "qwen_default_model": QWEN_DEFAULT_MODEL, "qwen_commit": QWEN_COMMIT,
        "ready": all_ready, "all_ready": all_ready,
        "install_needed": not all_ready,
        "engines": {"sovits": sovits_ready, "qwen": qwen_runtime and ffmpeg, "voxcpm": voxcpm_ready, "rvc": rvc_ready},
        "voxcpm_model": VOXCPM_MODEL_ID, "rvc_commit": RVC_COMMIT, "sovits_commit": SOVITS_COMMIT,
    }


# ---------------------------------------------------------------------------
# Audio preprocessing / subprocess protocol
# ---------------------------------------------------------------------------

def _audio_env(root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("HF_HOME", str(root / "huggingface"))
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if not env.get("HF_ENDPOINT"):
        try:
            sources = json.loads((root / "config" / "download-sources.local.json").read_text(encoding="utf-8"))
            endpoint = sources.get("hf_endpoint") if isinstance(sources, dict) else None
            if endpoint:
                env["HF_ENDPOINT"] = str(endpoint)
        except (OSError, ValueError):
            pass
    if extra:
        env.update(extra)
    return env


def _rvc_env(root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = _audio_env(root, extra)
    env.pop("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", None)
    env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    checkout = str(rvc_dir(studio_dir(root)))
    env["PYTHONPATH"] = checkout + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _sovits_env(root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = _audio_env(root, extra)
    # Upstream loads its own pinned checkpoints with weights_only=False.
    env.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
    env["PYTHONIOENCODING"] = "utf-8"
    checkout = str(sovits_dir(studio_dir(root)))
    env["PYTHONPATH"] = checkout + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def _qwen_env(root: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = _audio_env(root, extra)
    env.pop("TORCH_FORCE_WEIGHTS_ONLY_LOAD", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    return env


def _run_audio_tool(cmd: list[str], timeout: int, runner=None):
    if runner is not None:
        return runner(cmd, timeout)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def _tracked_tool(state, cmd: list[str], timeout: int) -> subprocess.CompletedProcess:
    """Run ffmpeg/ffprobe through the job's cancellable process slot."""
    proc = state.launch("audio", cmd, dict(os.environ))
    if proc is None:
        return subprocess.CompletedProcess(cmd, 1, "", "任务已取消")
    try:
        output, _ = proc.communicate(timeout=timeout)
        return subprocess.CompletedProcess(cmd, proc.returncode or 0, output or "", "")
    except subprocess.TimeoutExpired:
        with suppress(OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        with suppress(OSError, subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        return subprocess.CompletedProcess(cmd, 1, "", "音频处理超时")
    finally:
        with state.lock:
            if state.audio_proc is proc:
                state.audio_proc = None


def _merge_tts_reference(refs: list[dict], output: Path, tmp: Path, runner=None) -> Path:
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        raise AudioJobError("未找到 ffmpeg，请先安装语音引擎或安装 ffmpeg")
    limit_bytes = TTS_MAX_REF_SECONDS * 16000 * 2
    remaining = limit_bytes
    chunks: list[bytes] = []
    for index, item in enumerate(refs):
        if chunks and remaining <= 8000:
            break
        target = tmp / f"ref-{index}.wav"
        filter_chain = (
            "silenceremove=start_periods=1:start_duration=0.05:start_threshold=-45dB"
        )
        cmd = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", item["path"],
            "-vn", "-ac", "1", "-ar", "16000", "-t", str(remaining / 32000), "-af", filter_chain, "-c:a", "pcm_s16le", str(target),
        ]
        try:
            result = _run_audio_tool(cmd, 180, runner)
        except (OSError, subprocess.TimeoutExpired):
            raise AudioJobError(f"参考音频「{item['name']}」处理失败，请检查文件或 ffmpeg") from None
        if result.returncode or not target.is_file():
            raise AudioJobError(f"参考音频「{item['name']}」无法解码，请检查文件格式")
        try:
            with wave.open(str(target), "rb") as reader:
                if reader.getnchannels() != 1 or reader.getsampwidth() != 2 or reader.getframerate() != 16000:
                    raise AudioJobError("参考音频预处理结果异常，请重试")
                frames = min(reader.getnframes() * 2, remaining)
                data = reader.readframes(frames // 2)
        except (wave.Error, EOFError, OSError):
            raise AudioJobError(f"参考音频「{item['name']}」处理失败，请检查文件") from None
        if not data:
            continue
        if chunks:
            gap = bytes(min(8000, remaining))  # 250 ms of silence between clips
            chunks.append(gap)
            remaining -= len(gap)
        chunks.append(data[:remaining])
        remaining -= len(chunks[-1])
        if remaining <= 0:
            break
    if not chunks:
        raise AudioJobError("参考音频没有可用的声音，请上传清晰人声")
    with wave.open(str(output), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(b"".join(chunks))
    if output.stat().st_size <= 44:
        raise AudioJobError("参考音频没有可用的声音，请上传清晰人声")
    return output


def _normalize_vc_source(item: dict, output: Path, runner=None) -> Path:
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        raise AudioJobError("未找到 ffmpeg，请先安装语音引擎或安装 ffmpeg")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", item["path"],
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output),
    ]
    try:
        result = _run_audio_tool(cmd, 600, runner)
    except (OSError, subprocess.TimeoutExpired):
        raise AudioJobError(f"原声音频「{item['name']}」处理失败，请检查文件或 ffmpeg") from None
    if result.returncode or not output.is_file() or output.stat().st_size <= 44:
        raise AudioJobError(f"原声音频「{item['name']}」无法解码，请检查文件格式")
    return output


def _clamp_wav_duration(path: Path, min_sec: float, max_sec: float) -> None:
    """Ensure a PCM WAV sits strictly within [min_sec, max_sec] (e.g. GPT-SoVITS 3-10s rule)."""
    duration = _wav_duration(path)
    if duration is None or (min_sec <= duration <= max_sec):
        return
    with wave.open(str(path), "rb") as reader:
        params = reader.getparams()
        frames = reader.readframes(reader.getnframes())
    frame_bytes = params.nchannels * params.sampwidth
    min_bytes = int(min_sec * params.framerate) * frame_bytes
    max_bytes = int(max_sec * params.framerate) * frame_bytes
    if len(frames) > max_bytes:
        frames = frames[:max_bytes]
    elif len(frames) < min_bytes:
        frames = frames + bytes(min_bytes - len(frames))
    with wave.open(str(path), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(frames)


def _apply_speed(path: Path, speed_factor: float, runner=None) -> None:
    """Adjust speaking tempo via ffmpeg atempo (pitch-preserving) when speed_factor != 1.0."""
    if abs(speed_factor - 1.0) < 0.01:
        return
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        raise AudioJobError("未找到 ffmpeg，无法调整语速")
    rate = _wav_rate(path) or 24000
    tmp_out = path.with_name(path.stem + ".speed.wav")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(path),
        "-af", f"atempo={speed_factor:.4f}",
        "-ar", str(rate), "-c:a", "pcm_s16le", str(tmp_out),
    ]
    try:
        result = _run_audio_tool(cmd, 180, runner)
    except (OSError, subprocess.TimeoutExpired):
        raise AudioJobError("语速调整失败，请检查 ffmpeg") from None
    if result.returncode or not tmp_out.is_file() or tmp_out.stat().st_size <= 44:
        tmp_out.unlink(missing_ok=True)
        raise AudioJobError("语速调整失败，请尝试接近 1.0 的语速倍率")
    tmp_out.replace(path)


def _normalize_sovits_reference(item: dict, output: Path, rate: int = 32000, runner=None) -> Path:
    """Decode any accepted upload to the mono PCM WAV a cloning engine expects."""
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        raise AudioJobError("未找到 ffmpeg，请先安装语音引擎或安装 ffmpeg")
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", item["path"],
        "-vn", "-ac", "1", "-ar", str(rate), "-c:a", "pcm_s16le", str(output),
    ]
    try:
        result = _run_audio_tool(cmd, 180, runner)
    except (OSError, subprocess.TimeoutExpired):
        raise AudioJobError(f"参考音频「{item['name']}」处理失败，请检查文件或 ffmpeg") from None
    if result.returncode or not output.is_file() or output.stat().st_size <= 44:
        raise AudioJobError(f"参考音频「{item['name']}」无法解码，请检查文件格式")
    duration = _wav_duration(output)
    if duration is None or duration < MIN_REF_SECONDS:
        raise AudioJobError("参考音频太短，请上传至少 0.2 秒的清晰人声")
    return output


def _tts_command(root: Path, job: TTSJob, reference: Path, output: Path) -> list[str]:
    work = studio_dir(root)
    cmd = [
        str(tts_python(work)), "-u", "-m", "voxcpm.cli", "clone",
        "--text", job.text.strip(), "--reference-audio", str(reference), "--output", str(output),
        "--cfg-value", f"{job.cfg:g}", "--inference-timesteps", str(job.steps),
        "--no-denoiser", "--no-optimize",
        "--device", os.getenv("AUDIO_DEVICE", "auto"),
    ]
    model_dir = default_model_dir(work)
    cmd += ["--model-path", str(model_dir)]
    return cmd


def _rvc_command(root: Path, job: VCJob, voice: dict, source: Path, output: Path, index_rate: float) -> list[str]:
    work = studio_dir(root)
    cmd = [
        str(rvc_python(work)), "-u", "-m", "infer.cli",
        "--model", str(voice["model"]), "--input", str(source), "--output", str(output),
        "--pitch", str(job.pitch), "--f0-method", job.f0_method,
        "--index-rate", f"{index_rate:.3f}", "--rms-mix-rate", f"{job.rms_mix_rate:.3f}",
        "--protect", f"{job.protect:.3f}", "--format", "wav", "--overwrite",
    ]
    if voice.get("index") and index_rate > 0:
        cmd += ["--index", str(voice["index"])]
    if job.resample_sr:
        cmd += ["--resample-sr", str(job.resample_sr)]
    if job.speaker_id is not None:
        cmd += ["--speaker-id", str(job.speaker_id)]
    return cmd


def _sovits_job_payload(root: Path, job: TTSJob, reference: Path, output: Path) -> dict:
    """Serialise one GPT-SoVITS request for ``sovits_worker.py``."""
    checkout = str(sovits_dir(studio_dir(root)))
    return {
        "checkout": checkout,
        "text": job.text.strip(),
        "text_lang": job.text_lang,
        "reference": str(reference),
        "prompt_text": job.ref_text.strip(),
        "prompt_lang": job.prompt_lang,
        "speed_factor": job.speed_factor,
        "temperature": job.temperature,
        "top_k": job.top_k,
        "repetition_penalty": job.repetition_penalty,
        "seed": job.seed,
        "device": os.getenv("SOVITS_DEVICE") or os.getenv("AUDIO_DEVICE", "auto"),
        "output": str(output),
    }


def _sovits_command(root: Path, job_file: Path) -> list[str]:
    work = studio_dir(root)
    return [str(sovits_python(work)), "-u", str(HERE / "sovits_worker.py"), str(job_file)]


def _qwen_job_payload(root: Path, job: TTSJob, reference: Path, output: Path) -> dict:
    """Serialise one Qwen3-TTS clone request for ``qwen_worker.py``."""
    work = studio_dir(root)
    ref_text = job.ref_text.strip()
    return {
        "text": job.text.strip(),
        "language": job.text_lang,
        "reference": str(reference),
        "ref_text": ref_text,
        "x_vector_only_mode": not bool(ref_text),
        "model_dir": str(qwen_model_dir(work, job.qwen_model)),
        "model": job.qwen_model,
        "temperature": job.temperature,
        "top_k": job.top_k,
        "repetition_penalty": job.repetition_penalty,
        "seed": job.seed,
        "device": os.getenv("QWEN_TTS_DEVICE") or os.getenv("AUDIO_DEVICE", "auto"),
        "output": str(output),
    }


def _qwen_command(root: Path, job_file: Path) -> list[str]:
    work = studio_dir(root)
    return [str(qwen_python(work)), "-u", str(HERE / "qwen_worker.py"), str(job_file)]


def _append_log(current: dict, text: str) -> None:
    clean = text.strip()
    if not clean:
        return
    logs = current.setdefault("logs", [])
    logs.append(clean[:600])
    if len(logs) > LOG_LINES:
        del logs[:-LOG_LINES]


def _net_rx_bytes() -> int:
    """Total received bytes across non-loopback interfaces (Linux /proc/net/dev)."""
    try:
        total = 0
        with open("/proc/net/dev", encoding="utf-8") as handle:
            for line in handle.readlines()[2:]:
                if ":" not in line:
                    continue
                iface, rest = line.split(":", 1)
                if iface.strip() == "lo":
                    continue
                fields = rest.split()
                if fields:
                    total += int(fields[0])
        return total
    except (OSError, ValueError):
        return 0


def _parse_size_bytes(raw_value: str, raw_unit: str) -> int:
    value = float(raw_value)
    unit = raw_unit.upper()
    scale = {
        "B": 1,
        "KB": 1000,
        "KIB": 1024,
        "MB": 1000**2,
        "MIB": 1024**2,
        "GB": 1000**3,
        "GIB": 1024**3,
    }.get(unit, 1)
    return max(0, int(value * scale))


def _stream_process(state, current: dict, cmd: list[str], env: dict[str, str]) -> tuple[int, str]:
    """Launch an audio subprocess and translate its output into job status."""
    proc = state.launch("audio", cmd, env)
    if proc is None:
        return 1, "任务已取消"
    explicit_error = ""
    track_net = current.get("mode") == "install" or any("audio_setup.py" in str(arg) for arg in cmd)
    stop_event = threading.Event()
    now_mono = time.monotonic()
    init_rx = _net_rx_bytes() if track_net else 0
    tracker = {
        "job_start_ts": now_mono,
        "stage_start_ts": now_mono,
        "stage_rx_base": init_rx,
        "stage_est_bytes": 0,
        "uv_seen_bytes": 0,
        "uv_pkgs": set(),
    }

    def _net_monitor() -> None:
        prev_rx = init_rx
        prev_ts = now_mono
        smooth_bps = 0.0
        zero_ticks = 0
        while not stop_event.wait(1.0):
            cur_rx = _net_rx_bytes()
            cur_ts = time.monotonic()
            dt = max(0.2, cur_ts - prev_ts)
            drx = max(0, cur_rx - prev_rx)
            inst_bps = drx / dt
            if inst_bps <= 0:
                zero_ticks += 1
                smooth_bps = 0.0 if zero_ticks >= 2 else smooth_bps * 0.4
            else:
                zero_ticks = 0
                smooth_bps = inst_bps if smooth_bps <= 0 else (0.45 * inst_bps + 0.55 * smooth_bps)
            prev_rx = cur_rx
            prev_ts = cur_ts
            with state.lock:
                if current.get("state") != "running":
                    break
                downloaded = max(0, cur_rx - int(tracker["stage_rx_base"]))
                total = max(int(tracker["stage_est_bytes"]), int(tracker["uv_seen_bytes"]))
                elapsed = max(0.0, cur_ts - float(tracker["job_start_ts"]))
                stage_elapsed = max(1.0, cur_ts - float(tracker["stage_start_ts"]))
                progress_val = int(current.get("progress") or 0)
                eta: int | None = None
                if total > 0 and downloaded < total and smooth_bps >= 10_000:
                    avg_bps = downloaded / stage_elapsed
                    eff_bps = (0.5 * smooth_bps + 0.5 * avg_bps) if downloaded >= 1024**2 and avg_bps >= 10_000 else smooth_bps
                    eta = max(1, int((total - downloaded) / eff_bps))
                elif total == 0 and 5 <= progress_val < 100 and elapsed >= 5:
                    eta = max(1, int(elapsed * (100 - progress_val) / progress_val))
                current["net"] = {
                    "speed_bps": int(smooth_bps),
                    "downloaded_bytes": int(downloaded),
                    "total_bytes": int(total),
                    "eta_seconds": eta,
                    "elapsed_seconds": int(elapsed),
                }

    monitor_thread: threading.Thread | None = None
    if track_net:
        with state.lock:
            if current.get("state") == "running":
                current["net"] = {
                    "speed_bps": 0,
                    "downloaded_bytes": 0,
                    "total_bytes": 0,
                    "eta_seconds": None,
                    "elapsed_seconds": 0,
                }
        monitor_thread = threading.Thread(target=_net_monitor, name="audio-net-monitor", daemon=True)
        monitor_thread.start()

    try:
        with proc:
            for raw in proc.stdout:
                line = re.sub(r"(?i)https?://[^\s]+", "[下载地址]", raw.rstrip("\r\n"))
                with state.lock:
                    if current["state"] != "running":
                        continue
                    stripped = line.strip()
                    match = PROGRESS.match(stripped)
                    if match:
                        percent = max(0, min(100, int(match.group(1))))
                        current["progress"] = max(int(current.get("progress") or 0), percent)
                        message = match.group(2).strip()
                        if message:
                            current["message"] = message
                        if track_net:
                            tracker["stage_start_ts"] = time.monotonic()
                            tracker["stage_rx_base"] = _net_rx_bytes()
                            tracker["stage_est_bytes"] = 0
                            tracker["uv_seen_bytes"] = 0
                            tracker["uv_pkgs"].clear()
                    elif (est_match := PROGRESS_EST.match(stripped)) is not None:
                        if track_net:
                            tracker["stage_start_ts"] = time.monotonic()
                            tracker["stage_rx_base"] = _net_rx_bytes()
                            tracker["stage_est_bytes"] = int(est_match.group(1))
                            tracker["uv_seen_bytes"] = 0
                            tracker["uv_pkgs"].clear()
                    elif line.startswith("AUDIO_ERROR:"):
                        explicit_error = line[len("AUDIO_ERROR:"):].strip() or "语音任务失败"
                        _append_log(current, explicit_error)
                    else:
                        if track_net:
                            uv_match = UV_DOWNLOAD.match(line)
                            if uv_match:
                                pkg = uv_match.group(1)
                                if pkg not in tracker["uv_pkgs"]:
                                    tracker["uv_pkgs"].add(pkg)
                                    tracker["uv_seen_bytes"] += _parse_size_bytes(uv_match.group(2), uv_match.group(3))
                        low = line.lower()
                        if "saved audio to" in low:
                            current["progress"] = max(int(current.get("progress") or 0), 95)
                            current["message"] = "正在写入成品…"
                        elif any(tag in low for tag in (
                            "loading text2semantic weights", "loading vits weights", "loading cnhubert weights",
                            "loading bert weights", "loading gpt-sovits",
                        )):
                            current["progress"] = max(int(current.get("progress") or 0), 30)
                            current["message"] = "正在加载 GPT-SoVITS 模型…"
                        elif "model loaded" in low or "loaded voxcpm2model" in low:
                            current["progress"] = max(int(current.get("progress") or 0), 46)
                            current["message"] = "模型已加载，正在合成语音…"
                        elif "loading" in low and "model" in low:
                            current["progress"] = max(int(current.get("progress") or 0), 34)
                            current["message"] = "正在加载模型…"
                        if "out of memory" in low:
                            explicit_error = "显存不足，请关闭其他占用显卡的任务后重试"
                        elif "rvc-cli: error:" in low:
                            explicit_error = line.split("rvc-cli: error:", 1)[1].strip() or "RVC 转换失败"
                        elif "error:" in low and not explicit_error and "rvc-cli" not in low:
                            # Keep only the first library error as a fallback hint; the
                            # complete traceback stays available in the log panel.
                            explicit_error = line.strip()[:300]
                        _append_log(current, line)
        return proc.returncode or 0, explicit_error
    except Exception:
        with suppress(OSError, ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)
        raise
    finally:
        stop_event.set()
        if monitor_thread is not None:
            monitor_thread.join(timeout=1.5)
        with state.lock:
            if getattr(state, "audio_proc", None) is proc:
                state.audio_proc = None
            if track_net:
                current.pop("net", None)


async def _stream_upload(request: Request, folder: Path, limit: int) -> tuple[Path, int]:
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(prefix=".upload-", dir=folder, delete=False) as handle:
            temp = Path(handle.name)
            written = 0
            async for chunk in request.stream():
                if not chunk:
                    continue
                written += len(chunk)
                if written > limit:
                    raise HTTPException(413, f"文件过大，单个文件不能超过 {limit // 1024**2} MB")
                handle.write(chunk)
        return temp, written
    except (Exception, asyncio.CancelledError):
        if temp is not None:
            temp.unlink(missing_ok=True)
        raise


def _range_response(request: Request, path: Path, media_type: str, download_name: str | None = None):
    if download_name:
        return FileResponse(path, media_type=media_type, filename=download_name, headers={"Accept-Ranges": "bytes"})
    header = request.headers.get("range")
    if not header:
        return FileResponse(path, media_type=media_type, headers={"Accept-Ranges": "bytes"})
    size = path.stat().st_size
    match = re.fullmatch(r"bytes=([0-9]{0,18})-([0-9]{0,18})", header)
    if not match or not any(match.groups()):
        raise HTTPException(416, headers={"Content-Range": f"bytes */{size}"})
    first, last = match.groups()
    start = int(first) if first else max(0, size - int(last))
    end = min(size - 1, int(last)) if first and last else size - 1
    if start > end or start >= size:
        raise HTTPException(416, headers={"Content-Range": f"bytes */{size}"})

    def chunks():
        with path.open("rb") as stream:
            stream.seek(start)
            left = end - start + 1
            while left:
                data = stream.read(min(left, 256 * 1024))
                if not data:
                    break
                yield data
                left -= len(data)

    headers = {
        "Accept-Ranges": "bytes", "Content-Length": str(end - start + 1),
        "Content-Range": f"bytes {start}-{end}/{size}",
    }
    return StreamingResponse(chunks(), status_code=206, media_type=media_type, headers=headers)


# ---------------------------------------------------------------------------
# FastAPI routes
# ---------------------------------------------------------------------------

def install(app, state) -> None:
    root = state.repo_root
    if not hasattr(state, "audio_status"):
        state.audio_status = {"state": "idle", "message": "等待开始", "progress": 0, "logs": []}
    if not hasattr(state, "audio_proc"):
        state.audio_proc = None

    def public_status() -> dict:
        with state.lock:
            data = dict(state.audio_status)
            data["logs"] = list(data.get("logs") or [])
            audio_busy = data.get("state") in ("running", "stopping")
            data["audio_busy"] = audio_busy
            data["busy"] = state.busy() or bool(state.uploads) or state.download_status["state"] == "running"
        data["runtime"] = _runtime_status(root)
        data["refs"] = [_public_ref(item) for item in _list_refs(root)]
        data["voices"] = _list_voices(root)
        data["outputs"] = _list_outputs(root)
        data["limits"] = {
            "max_refs": MAX_REFS, "ref_limit": REF_LIMIT, "ref_quota": REF_QUOTA,
            "max_ref_seconds": MAX_REF_SECONDS, "tts_max_ref_seconds": TTS_MAX_REF_SECONDS,
            "tts_max_text": TTS_MAX_TEXT, "voice_model_limit": VOICE_MODEL_LIMIT,
            "voice_index_limit": VOICE_INDEX_LIMIT,
        }
        return data

    @app.get("/audio.js")
    def audio_script():
        return FileResponse(HERE / "audio.js", media_type="text/javascript", headers={"Cache-Control": "no-store"})

    @app.get("/api/audio/status")
    def status():
        return public_status()

    def _upload_blocked() -> bool:
        """Allow uploading refs/voices while only the voice engine installer is running."""
        if state.closing or state.uploads:
            return True
        if any(
            s["state"] in ("running", "stopping")
            for s in (state.train_status, state.gen_status, state.gem_status, state.h3_status)
        ):
            return True
        audio = state.audio_status
        return audio.get("state") in ("running", "stopping") and audio.get("mode") != "install"

    # ---- Reference audio library -----------------------------------------

    @app.post("/api/audio/refs")
    async def upload_ref(request: Request, filename: str = "voice.wav"):
        display = _safe_display_name(filename, "voice.wav")
        ext = Path(display).suffix.lower()
        if ext not in AUDIO_EXTS:
            raise HTTPException(422, "仅支持 WAV、MP3、FLAC、M4A、OGG、OPUS、WebM 或 AAC 音频")
        folder = _ensure_dir(refs_dir(root), "参考音频目录")
        with state.lock:
            if _upload_blocked():
                raise HTTPException(409, "已有任务或上传进行中，请稍后再试")
            existing = _list_refs(root)
            if len(existing) >= MAX_REFS:
                raise HTTPException(422, f"参考音频最多保留 {MAX_REFS} 段，请先移除不用的片段")
            used = sum(int(item.get("size") or 0) for item in existing)
            if used >= REF_QUOTA:
                raise HTTPException(413, "参考音频总容量已满，请先移除不用的片段")
            state.uploads += 1
        temp: Path | None = None
        dest: Path | None = None
        try:
            temp, written = await _stream_upload(request, folder, REF_LIMIT)
            if written + used > REF_QUOTA:
                raise HTTPException(413, "参考音频总容量不能超过 1 GB，请先移除不用的片段")
            if written < 64:
                raise HTTPException(422, "音频文件无效或为空")
            with temp.open("rb") as stream:
                head = stream.read(64)
            if not _audio_magic_ok(head, ext):
                raise HTTPException(422, "音频文件头与扩展名不符，请上传有效的音频文件")
            duration = await asyncio.to_thread(_upload_duration, temp, ext)
            key = f"ref-{secrets.token_hex(8)}"
            dest = folder / f"{key}{ext}"
            meta = {
                "id": key, "name": display, "ext": ext, "size": written,
                "duration": round(duration, 3) if duration is not None else None,
                "created": time.time(),
            }
            temp.replace(dest)
            temp = None
            try:
                _atomic_json(folder / f"{key}.json", meta)
            except OSError:
                dest.unlink(missing_ok=True)
                raise
            return {"ok": True, "ref": _public_ref(meta)}
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
            with state.lock:
                state.uploads -= 1

    @app.get("/api/audio/refs/{ref_id}")
    def get_ref(request: Request, ref_id: str):
        meta, path = _ref_record(root, ref_id)
        return _range_response(request, path, _mime_for_ext(meta["ext"]))

    @app.patch("/api/audio/refs/{ref_id}")
    def rename_ref(ref_id: str, body: RefRename):
        with state.files_lock, state.lock:
            if _upload_blocked():
                raise HTTPException(409, "已有任务或上传进行中，请稍后再试")
            meta, _path = _ref_record(root, ref_id)
            raw = body.name.strip()
            if not raw:
                raise HTTPException(422, "名称不能为空")
            ext = str(meta.get("ext") or "")
            if ext and not raw.lower().endswith(ext.lower()):
                raw = raw + ext
            display = _safe_display_name(raw, meta["name"])
            meta = dict(meta, name=display)
            _atomic_json(refs_dir(root) / f"{ref_id}.json", meta)
            return {"ok": True, "ref": _public_ref(meta)}

    @app.delete("/api/audio/refs/{ref_id}")
    def delete_ref(ref_id: str):
        with state.files_lock, state.lock:
            if state.busy() or state.uploads:
                raise HTTPException(409, "请等待当前任务或上传结束后再移除参考音频")
            _meta, path = _ref_record(root, ref_id)
            path.unlink(missing_ok=True)
            (refs_dir(root) / f"{ref_id}.json").unlink(missing_ok=True)
        return {"ok": True}

    # ---- User-trained RVC voices -----------------------------------------

    @app.post("/api/audio/voices")
    async def upload_voice(request: Request, filename: str = "voice.pth"):
        display = _safe_display_name(filename, "voice.pth")
        if Path(display).suffix.lower() != ".pth":
            raise HTTPException(422, "请上传 RVC 训练好的 .pth 音色模型")
        folder = _ensure_dir(voices_dir(root), "音色目录")
        with state.lock:
            if _upload_blocked():
                raise HTTPException(409, "已有任务或上传进行中，请稍后再试")
            state.uploads += 1
        temp: Path | None = None
        voice_id = ""
        try:
            temp, written = await _stream_upload(request, folder, VOICE_MODEL_LIMIT)
            if written < 1024:
                raise HTTPException(422, "音色模型文件过小或无效")
            with temp.open("rb") as stream:
                head = stream.read(4)
            if not (head == b"PK\x03\x04" or head[:1] == b"\x80"):
                raise HTTPException(422, "请上传有效的 RVC .pth 音色模型文件")
            stem = Path(display).stem.strip()[:80] or "音色"
            with state.lock:
                voice_id = _unique_voice_id(folder, stem)
                directory = folder / voice_id
                directory.mkdir()
            temp.replace(directory / "model.pth")
            temp = None
            meta = {"id": voice_id, "name": stem, "original": display, "created": time.time()}
            _atomic_json(directory / "voice.json", meta)
            return {"ok": True, "voice": _public_voice(_voice_record(root, voice_id))}
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
            with state.lock:
                state.uploads -= 1

    @app.post("/api/audio/voices/{voice_id}/index")
    async def upload_index(request: Request, voice_id: str, filename: str = "index.index"):
        display = _safe_display_name(filename, "index.index")
        if not display.lower().endswith(".index"):
            raise HTTPException(422, "请上传 RVC 的 .index 检索索引文件")
        with state.lock:
            if _upload_blocked():
                raise HTTPException(409, "已有任务或上传进行中，请稍后再试")
            info = _voice_record(root, voice_id)
            state.uploads += 1
        temp: Path | None = None
        try:
            temp, written = await _stream_upload(request, info["path"], VOICE_INDEX_LIMIT)
            if written < 128:
                raise HTTPException(422, "索引文件为空或无效")
            temp.replace(info["path"] / "index.index")
            temp = None
            meta_file = info["path"] / "voice.json"
            meta = _metadata(meta_file) or {"id": voice_id, "name": info["name"], "created": info["created"]}
            meta["index_name"] = display
            meta["has_index"] = True
            _atomic_json(meta_file, meta)
            return {"ok": True, "voice": _public_voice(_voice_record(root, voice_id))}
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
            with state.lock:
                state.uploads -= 1

    @app.delete("/api/audio/voices/{voice_id}")
    def delete_voice(voice_id: str):
        with state.files_lock, state.lock:
            if state.busy() or state.uploads:
                raise HTTPException(409, "请等待当前任务或上传结束后再移除音色")
            info = _voice_record(root, voice_id)
            _remove_tree_safe(info["path"])
        return {"ok": True}

    # ---- Output files -----------------------------------------------------

    @app.get("/api/audio/outputs/{name}")
    def get_output(request: Request, name: str, download: bool = False):
        path = checked(outputs_dir(root), OUTPUT, name)
        if download:
            return _range_response(request, path, "audio/wav", download_name=name)
        return _range_response(request, path, "audio/wav")

    @app.delete("/api/audio/outputs/{name}")
    def delete_output(name: str):
        with state.files_lock, state.lock:
            if state.busy():
                raise HTTPException(409, "请等待当前任务结束后再删除成品")
            path = checked(outputs_dir(root), OUTPUT, name)
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
            if state.audio_status.get("output", {}).get("name") == name:
                state.audio_status = {"state": "idle", "message": "成品已删除", "progress": 0, "logs": []}
        return {"ok": True}

    # ---- Engine installer --------------------------------------------------

    @app.post("/api/audio/install")
    def install_engine(job: InstallEnginesJob | None = None):
        all_engines = ("sovits", "qwen", "voxcpm", "rvc")
        selected = list(dict.fromkeys(job.engines)) if (job and job.engines is not None) else list(all_engines)
        if not selected:
            raise HTTPException(422, "请至少选择一个要安装的语音引擎")
        label_map = {"sovits": "GPT-SoVITS", "qwen": "Qwen3-TTS", "voxcpm": "VoxCPM2", "rvc": "RVC"}
        chosen_label = "、".join(label_map[e] for e in selected)
        with state.files_lock, state.lock:
            if state.busy() or state.uploads or state.download_status["state"] == "running":
                raise HTTPException(409, "已有任务运行中，请稍后再安装语音引擎")
            work = studio_dir(root)
            if work.is_symlink():
                raise HTTPException(409, "语音引擎目录不能是链接")
            work.mkdir(parents=True, exist_ok=True)
            current = {
                "state": "running", "mode": "install", "message": f"正在准备安装：{chosen_label}…",
                "progress": 0, "logs": [], "created": time.time(),
            }
            state.audio_status = current
            state.audio_proc = None

        def worker():
            error = "语音引擎安装失败，请查看运行日志"
            try:
                cmd = [sys.executable, "-u", str(HERE / "audio_setup.py"), str(root)]
                if "voxcpm" not in selected:
                    cmd.append("--skip-tts")
                if "rvc" not in selected:
                    cmd.append("--skip-rvc")
                if "sovits" not in selected:
                    cmd.append("--skip-sovits")
                if "qwen" not in selected:
                    cmd.append("--skip-qwen")
                rc, explicit = _stream_process(state, current, cmd, _audio_env(root))
                with state.lock:
                    if current["state"] != "running":
                        return
                    if rc:
                        raise AudioJobError(explicit or error)
                    current.update(state="done", progress=100, message=f"{chosen_label} 已就绪")
            except AudioJobError as exc:
                with state.lock:
                    if current["state"] == "running":
                        current.update(state="error", message=str(exc) or error)
            except Exception:
                logger.exception("语音引擎安装失败")
                with state.lock:
                    if current["state"] == "running":
                        current.update(state="error", message=error)

        state.run_worker("audio", worker)
        return {"ok": True, "engines": selected}

    # ---- Cloning TTS -------------------------------------------------------

    @app.post("/api/audio/tts")
    def start_tts(job: TTSJob):
        text = job.text.strip()
        if not text:
            raise HTTPException(422, "请输入要生成的文字")
        if len(job.refs) != len(set(job.refs)):
            raise HTTPException(422, "同一段参考音频只能选择一次")
        if job.engine == "sovits":
            if job.text_lang not in SOVITS_LANGUAGES:
                raise HTTPException(422, "GPT-SoVITS 不支持所选的目标语言")
            if job.prompt_lang not in SOVITS_LANGUAGES:
                raise HTTPException(422, "GPT-SoVITS 不支持所选的参考文本语言")
        elif job.engine == "qwen" and job.text_lang not in QWEN_LANGUAGES:
            raise HTTPException(422, "Qwen3-TTS 不支持所选的目标语言")
        with state.files_lock, state.lock:
            if state.busy() or state.uploads or state.download_status["state"] == "running":
                raise HTTPException(409, "已有任务运行中，请稍后再试")
            runtime = _runtime_status(root)
            if job.engine == "sovits":
                if not (runtime["sovits_runtime"] and runtime["ffmpeg"]):
                    raise HTTPException(409, "请先点击「安装语音引擎」准备 GPT-SoVITS 运行环境")
            elif job.engine == "qwen":
                if not (runtime["qwen_runtime"] and runtime["ffmpeg"]):
                    raise HTTPException(409, "请先点击「安装语音引擎」准备 Qwen3-TTS 运行环境")
            elif not runtime["tts_ready"]:
                raise HTTPException(409, "请先点击「安装语音引擎」准备 VoxCPM2 运行环境")
            refs = []
            for ref_id in job.refs:
                meta, path = _ref_record(root, ref_id)
                refs.append({"id": ref_id, "name": meta["name"], "path": str(path)})
            outputs = _ensure_dir(outputs_dir(root), "语音成品目录")
            temps = _ensure_dir(temp_dir(root), "语音临时目录")
            key = f"tts-{secrets.token_hex(8)}"
            dest = outputs / f"{key}.wav"
            current = {
                "state": "running", "mode": "tts", "message": "正在准备克隆语音…", "progress": 0,
                "logs": [], "job": key, "created": time.time(),
            }
            state.audio_status = current
            state.audio_proc = None

        def worker():
            error = "语音生成失败，请查看运行日志"
            run_tool = lambda cmd, timeout: _tracked_tool(state, cmd, timeout)
            try:
                with tempfile.TemporaryDirectory(prefix="tts-", dir=temps) as tmp_name:
                    tmp = Path(tmp_name)
                    if job.engine == "qwen":
                        with state.lock:
                            if current["state"] != "running":
                                return
                            current.update(progress=8, message="正在整理 Qwen3-TTS 参考音频…")
                        first = refs[0]
                        reference = _normalize_sovits_reference(first, tmp / "reference.wav", rate=24000, runner=run_tool)
                        with state.lock:
                            if current["state"] != "running":
                                return
                            current.update(progress=14, message="正在加载 Qwen3-TTS 并克隆音色（首次会下载模型）…")
                        output = tmp / "output.wav"
                        if not runtime["qwen_models"].get(job.qwen_model):
                            setup = [
                                sys.executable, "-u", str(HERE / "audio_setup.py"), str(root),
                                "--qwen-model-only", job.qwen_model,
                            ]
                            rc, explicit = _stream_process(state, current, setup, _audio_env(root))
                            if rc:
                                raise AudioJobError(explicit or f"Qwen3-TTS {job.qwen_model} 模型下载或校验失败")
                        job_file = tmp / "qwen-job.json"
                        job_file.write_text(
                            json.dumps(_qwen_job_payload(root, job, reference, output), ensure_ascii=False),
                            encoding="utf-8",
                        )
                        cmd = _qwen_command(root, job_file)
                        rc, explicit = _stream_process(state, current, cmd, _qwen_env(root))
                        with state.lock:
                            if current["state"] != "running":
                                return
                            if rc:
                                raise AudioJobError(explicit or error)
                            if not output.is_file() or output.stat().st_size < 1024:
                                raise AudioJobError("Qwen3-TTS 没有生成有效音频，请查看运行日志")
                            current.update(progress=96, message="正在保存成品…")
                        _apply_speed(output, job.speed_factor, runner=run_tool)
                        with state.lock:
                            if current["state"] != "running":
                                return
                            output.replace(dest)
                            duration = _probe_duration(dest)
                            ref_text = job.ref_text.strip()
                            meta = {
                                "name": dest.name, "kind": "tts", "engine": "qwen",
                                "title": text[:60] + ("…" if len(text) > 60 else ""),
                                "text": text, "refs": [first["name"]],
                                "voice_name": f"Qwen3-TTS {job.qwen_model} 零样本克隆",
                                "engine_version": job.qwen_model,
                                "ref_text": ref_text, "prompt_mode": "icl" if ref_text else "x_vector_only",
                                "text_lang": job.text_lang,
                                "speed_factor": job.speed_factor,
                                "temperature": job.temperature, "top_k": job.top_k,
                                "repetition_penalty": job.repetition_penalty, "seed": job.seed,
                                "duration": round(duration, 3) if duration is not None else None,
                                "sample_rate": _wav_rate(dest) or 24000, "created": time.time(),
                            }
                            _atomic_json(dest.with_suffix(".json"), meta)
                            public = _public_output(meta)
                            current.update(state="done", progress=100, message="Qwen3-TTS 克隆语音已生成", output=public)
                        return
                    if job.engine == "sovits":
                        with state.lock:
                            if current["state"] != "running":
                                return
                            current.update(progress=8, message="正在整理 GPT-SoVITS 参考音频…")
                        first = refs[0]
                        reference = _normalize_sovits_reference(first, tmp / "reference.wav", runner=run_tool)
                        _clamp_wav_duration(reference, 3.2, 9.8)
                        with state.lock:
                            if current["state"] != "running":
                                return
                            current.update(progress=14, message="正在加载 GPT-SoVITS 并克隆音色（首次会下载模型）…")
                        output = tmp / "output.wav"
                        if not runtime["sovits_assets"]:
                            setup = [sys.executable, "-u", str(HERE / "audio_setup.py"), str(root), "--sovits-assets-only"]
                            rc, explicit = _stream_process(state, current, setup, _audio_env(root))
                            if rc:
                                raise AudioJobError(explicit or "GPT-SoVITS 模型资源下载或校验失败")
                        job_file = tmp / "sovits-job.json"
                        job_file.write_text(
                            json.dumps(_sovits_job_payload(root, job, reference, output), ensure_ascii=False),
                            encoding="utf-8",
                        )
                        cmd = _sovits_command(root, job_file)
                        rc, explicit = _stream_process(state, current, cmd, _sovits_env(root))
                        with state.lock:
                            if current["state"] != "running":
                                return
                            if rc:
                                raise AudioJobError(explicit or error)
                            if not output.is_file() or output.stat().st_size < 1024:
                                raise AudioJobError("GPT-SoVITS 没有生成有效音频，请查看运行日志")
                            current.update(progress=96, message="正在保存成品…")
                            output.replace(dest)
                            duration = _probe_duration(dest)
                            ref_text = job.ref_text.strip()
                            meta = {
                                "name": dest.name, "kind": "tts", "engine": "sovits",
                                "title": text[:60] + ("…" if len(text) > 60 else ""),
                                "text": text, "refs": [first["name"]],
                                "voice_name": "GPT-SoVITS v2 零样本克隆",
                                "engine_version": SOVITS_VERSION,
                                "ref_text": ref_text, "prompt_mode": "text" if ref_text else "text_free",
                                "text_lang": job.text_lang, "prompt_lang": job.prompt_lang,
                                "speed_factor": job.speed_factor, "temperature": job.temperature,
                                "top_k": job.top_k, "repetition_penalty": job.repetition_penalty,
                                "seed": job.seed,
                                "duration": round(duration, 3) if duration is not None else None,
                                "sample_rate": 32000, "created": time.time(),
                            }
                            _atomic_json(dest.with_suffix(".json"), meta)
                            public = _public_output(meta)
                            current.update(state="done", progress=100, message="GPT-SoVITS 克隆语音已生成", output=public)
                        return
                    with state.lock:
                        if current["state"] != "running":
                            return
                        current.update(progress=8, message="正在整理参考音频…")
                    reference = _merge_tts_reference(refs, tmp / "reference.wav", tmp, runner=run_tool)
                    with state.lock:
                        if current["state"] != "running":
                            return
                        current.update(progress=24, message="正在加载 VoxCPM2 并克隆音色（首次会下载模型）…")
                    output = tmp / "output.wav"
                    if not runtime["tts_model"]:
                        setup = [sys.executable, "-u", str(HERE / "audio_setup.py"), str(root), "--model-only"]
                        rc, explicit = _stream_process(state, current, setup, _audio_env(root))
                        if rc:
                            raise AudioJobError(explicit or "VoxCPM2 模型下载或校验失败")
                    cmd = _tts_command(root, job, reference, output)
                    rc, explicit = _stream_process(state, current, cmd, _audio_env(root))
                    with state.lock:
                        if current["state"] != "running":
                            return
                        if rc:
                            raise AudioJobError(explicit or error)
                        if not output.is_file() or output.stat().st_size < 1024:
                            raise AudioJobError("VoxCPM2 没有生成有效音频，请查看运行日志")
                        current.update(progress=96, message="正在保存成品…")
                    _apply_speed(output, job.speed_factor, runner=run_tool)
                    with state.lock:
                        if current["state"] != "running":
                            return
                        output.replace(dest)
                        duration = _probe_duration(dest)
                        meta = {
                            "name": dest.name, "kind": "tts", "engine": "voxcpm",
                            "title": text[:60] + ("…" if len(text) > 60 else ""),
                            "text": text, "refs": [item["name"] for item in refs],
                            "voice_name": "参考音频克隆", "duration": round(duration, 3) if duration is not None else None,
                            "sample_rate": 48000, "steps": job.steps, "cfg": job.cfg,
                            "speed_factor": job.speed_factor,
                            "created": time.time(),
                        }
                        _atomic_json(dest.with_suffix(".json"), meta)
                        public = _public_output(meta)
                        current.update(state="done", progress=100, message="克隆语音已生成", output=public)
            except AudioJobError as exc:
                with state.lock:
                    if current["state"] == "running":
                        current.update(state="error", message=str(exc) or error)
            except Exception:
                logger.exception("语音克隆任务失败")
                with state.lock:
                    if current["state"] == "running":
                        current.update(state="error", message=error)

        state.run_worker("audio", worker)
        return {"ok": True, "job": key}

    # ---- RVC timbre conversion --------------------------------------------

    @app.post("/api/audio/vc")
    def start_vc(job: VCJob):
        if job.resample_sr and not (16000 <= job.resample_sr <= 48000):
            raise HTTPException(422, "输出采样率需为自动或 16000–48000 Hz")
        with state.files_lock, state.lock:
            if state.busy() or state.uploads or state.download_status["state"] == "running":
                raise HTTPException(409, "已有任务运行中，请稍后再试")
            runtime = _runtime_status(root)
            if not runtime["rvc_ready"]:
                raise HTTPException(409, "请先点击「安装语音引擎」准备 RVC 运行环境")
            ref_meta, ref_path = _ref_record(root, job.input)
            voice = _voice_record(root, job.voice)
            index_rate = job.index_rate if voice.get("index") else 0.0
            outputs = _ensure_dir(outputs_dir(root), "语音成品目录")
            temps = _ensure_dir(temp_dir(root), "语音临时目录")
            key = f"vc-{secrets.token_hex(8)}"
            dest = outputs / f"{key}.wav"
            current = {
                "state": "running", "mode": "vc", "message": "正在准备音色转换…", "progress": 0,
                "logs": [], "job": key, "created": time.time(),
            }
            state.audio_status = current
            state.audio_proc = None
            source_info = {"name": ref_meta["name"], "path": str(ref_path)}

        def worker():
            error = "音色转换失败，请查看运行日志"
            run_tool = lambda cmd, timeout: _tracked_tool(state, cmd, timeout)
            try:
                with tempfile.TemporaryDirectory(prefix="vc-", dir=temps) as tmp_name:
                    tmp = Path(tmp_name)
                    with state.lock:
                        if current["state"] != "running":
                            return
                        current.update(progress=8, message="正在整理原声音频…")
                    source = _normalize_vc_source(source_info, tmp / "source.wav", runner=run_tool)
                    with state.lock:
                        if current["state"] != "running":
                            return
                        current.update(progress=22, message="正在加载 RVC 音色并转换…")
                    output = tmp / "output.wav"
                    cmd = _rvc_command(root, job, voice, source, output, index_rate)
                    rc, explicit = _stream_process(state, current, cmd, _rvc_env(root, {"OMP_NUM_THREADS": "1"}))
                    with state.lock:
                        if current["state"] != "running":
                            return
                        if rc:
                            raise AudioJobError(explicit or error)
                        if not output.is_file() or output.stat().st_size < 1024:
                            raise AudioJobError("RVC 没有生成有效音频，请查看运行日志")
                        current.update(progress=96, message="正在保存成品…")
                        output.replace(dest)
                        duration = _probe_duration(dest)
                        meta = {
                            "name": dest.name, "kind": "vc", "title": f"{voice['name']} · 音色转换",
                            "source_name": source_info["name"], "source": source_info["name"],
                            "voice_id": voice["id"], "voice_name": voice["name"],
                            "has_index": bool(voice.get("index")), "index_rate": index_rate,
                            "pitch": job.pitch, "f0_method": job.f0_method,
                            "rms_mix_rate": job.rms_mix_rate, "protect": job.protect,
                            "resample_sr": job.resample_sr, "speaker_id": job.speaker_id,
                            "duration": round(duration, 3) if duration is not None else None,
                            "created": time.time(),
                        }
                        _atomic_json(dest.with_suffix(".json"), meta)
                        public = _public_output(meta)
                        current.update(state="done", progress=100, message="音色转换已完成", output=public)
            except AudioJobError as exc:
                with state.lock:
                    if current["state"] == "running":
                        current.update(state="error", message=str(exc) or error)
            except Exception:
                logger.exception("音色转换任务失败")
                with state.lock:
                    if current["state"] == "running":
                        current.update(state="error", message=error)

        state.run_worker("audio", worker)
        return {"ok": True, "job": key}

    @app.post("/api/audio/train_voice")
    def start_voice_train(job: VoiceTrainJob):
        voice_name = job.name.strip()
        if not voice_name:
            raise HTTPException(422, "请输入要训练的音色名称")
        if len(job.refs) != len(set(job.refs)):
            raise HTTPException(422, "同一段训练素材只能选择一次")
        with state.files_lock, state.lock:
            if state.busy() or state.uploads or state.download_status["state"] == "running":
                raise HTTPException(409, "已有任务运行中，请稍后再试")
            runtime = _runtime_status(root)
            if not runtime["rvc_ready"]:
                raise HTTPException(409, "请先点击「安装 / 补全语音引擎」准备 RVC 运行环境")
            refs = []
            for ref_id in job.refs:
                meta, path = _ref_record(root, ref_id)
                refs.append({"id": ref_id, "name": meta["name"], "path": str(path)})
            voices_root = _ensure_dir(voices_dir(root), "音色目录")
            temps = _ensure_dir(temp_dir(root), "语音临时目录")
            key = f"vtrain-{secrets.token_hex(8)}"
            current = {
                "state": "running", "mode": "train_voice",
                "message": f"正在准备训练音色「{voice_name}」…", "progress": 2,
                "logs": [], "job": key, "created": time.time(),
            }
            state.audio_status = current
            state.audio_proc = None

        def worker():
            error = "音色训练失败，请查看运行日志"
            run_tool = lambda cmd, timeout: _tracked_tool(state, cmd, timeout)
            work = studio_dir(root)
            try:
                setup_cmd = [
                    sys.executable, "-u", str(HERE / "audio_setup.py"), str(root),
                    "--rvc-train-assets-only", "--rvc-sr", job.sr,
                ]
                rc, explicit = _stream_process(state, current, setup_cmd, _audio_env(root))
                if rc:
                    raise AudioJobError(explicit or "RVC 训练底模或依赖准备失败")
                with tempfile.TemporaryDirectory(prefix="vtrain-", dir=temps) as tmp_name:
                    tmp = Path(tmp_name)
                    dataset = tmp / "dataset"
                    dataset.mkdir()
                    with state.lock:
                        if current["state"] != "running":
                            return
                        current.update(progress=11, message="正在转换训练素材为标准 WAV…")
                    ffmpeg = _ffmpeg_bin()
                    if not ffmpeg:
                        raise AudioJobError("未找到 ffmpeg，请先安装语音引擎")
                    target_sr = "48000" if job.sr == "48k" else "40000"
                    for idx, item in enumerate(refs, start=1):
                        with state.lock:
                            if current["state"] != "running":
                                return
                        out_wav = dataset / f"clip_{idx:02d}.wav"
                        result = run_tool(
                            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                             "-i", item["path"], "-ac", "1", "-ar", target_sr, "-c:a", "pcm_s16le", str(out_wav)],
                            timeout=180,
                        )
                        if result.returncode or not out_wav.is_file() or out_wav.stat().st_size < 1024:
                            raise AudioJobError(f"无法读取训练音频「{item['name']}」，请确认文件有效")
                    out_model = tmp / "model.pth"
                    out_index = tmp / "index.index"
                    exp_name = f"chux_{secrets.token_hex(4)}"
                    payload = {
                        "rvc_dir": str(rvc_dir(work)),
                        "dataset_dir": str(dataset),
                        "exp_name": exp_name,
                        "sr": job.sr,
                        "epochs": job.epochs,
                        "batch_size": job.batch_size,
                        "save_every": min(job.save_every, job.epochs),
                        "f0_method": job.f0_method,
                        "cache_gpu": job.cache_gpu,
                        "output_model": str(out_model),
                        "output_index": str(out_index),
                    }
                    job_file = tmp / "rvc-train-job.json"
                    job_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                    cmd = [str(rvc_python(work)), "-u", str(HERE / "rvc_train_worker.py"), str(job_file)]
                    rc, explicit = _stream_process(state, current, cmd, _rvc_env(root))
                    with state.lock:
                        if current["state"] != "running":
                            return
                        if rc:
                            raise AudioJobError(explicit or error)
                        if not out_model.is_file() or out_model.stat().st_size < 1024:
                            raise AudioJobError("音色训练未生成有效 .pth 文件，请查看运行日志")
                        voice_id = _unique_voice_id(voices_root, voice_name)
                        dest_dir = voices_root / voice_id
                        dest_dir.mkdir()
                        shutil.move(str(out_model), str(dest_dir / "model.pth"))
                        has_index = False
                        if out_index.is_file() and out_index.stat().st_size > 128:
                            shutil.move(str(out_index), str(dest_dir / "index.index"))
                            has_index = True
                        meta = {
                            "id": voice_id,
                            "name": voice_name,
                            "original": f"{voice_name}.pth",
                            "has_index": has_index,
                            "index_name": f"{voice_name}.index" if has_index else "",
                            "sr": job.sr,
                            "epochs": job.epochs,
                            "trained": True,
                            "created": time.time(),
                        }
                        _atomic_json(dest_dir / "voice.json", meta)
                        public = _public_voice(_voice_record(root, voice_id))
                        current.update(
                            state="done", progress=100,
                            message=f"音色「{voice_name}」训练完成，已加入 RVC 音色库",
                            voice=public,
                        )
            except AudioJobError as exc:
                with state.lock:
                    if current["state"] == "running":
                        current.update(state="error", message=str(exc) or error)
            except Exception:
                logger.exception("音色训练任务失败")
                with state.lock:
                    if current["state"] == "running":
                        current.update(state="error", message=error)

        state.run_worker("audio", worker)
        return {"ok": True, "job": key}

    @app.post("/api/audio/stop")
    def stop():
        return state.stop("audio")
