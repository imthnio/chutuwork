"""Isolated GPT-SoVITS v2 zero-shot TTS worker.

Runs inside ``extensions/audio-studio/sovits/.venv`` and is launched by
``audio_backend`` as a short-lived subprocess. One job = one JSON file:

    python sovits_worker.py /tmp/job.json

The worker changes into the pinned bilibili/GPT-SoVITS checkout (the upstream
text frontends resolve ``GPT_SoVITS/...`` relative to the working directory),
loads the v2 GPT + SoVITS generator with the downloaded Chinese RoBERTa and
CNHuBERT backbones, synthesises one utterance and writes a 32 kHz mono WAV.
Progress uses the shared ``AUDIO:<percent>:<message>`` protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

VERSION = "v2"
SAMPLE_RATE = 32000


def progress(percent: int, message: str) -> None:
    print(f"AUDIO:{max(0, min(100, int(percent)))}:{message}", flush=True)


def build_configs(checkout: Path, device: str) -> dict:
    """Return the custom block consumed by ``TTS_Config``.

    Upstream only honours overrides nested under ``custom``; a flat dict would
    silently fall back to its bundled relative paths. All paths are absolute
    so the worker works regardless of how the checkout was reached.
    """
    models = checkout / "GPT_SoVITS" / "pretrained_models"
    return {
        "custom": {
            "device": device,
            "is_half": device.startswith("cuda"),
            "version": VERSION,
            "t2s_weights_path": str(
                models / "gsv-v2final-pretrained" / "s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
            ),
            "vits_weights_path": str(models / "gsv-v2final-pretrained" / "s2G2333k.pth"),
            "cnhuhbert_base_path": str(models / "chinese-hubert-base"),
            "bert_base_path": str(models / "chinese-roberta-wwm-ext-large"),
        }
    }


def resolve_device(torch_module, requested: str | None) -> str:
    requested = (requested or "auto").strip().lower()
    available = bool(torch_module.cuda.is_available())
    if requested in {"auto", "cuda", "gpu"}:
        return "cuda" if available else "cpu"
    if requested.startswith("cuda"):
        return requested if available else "cpu"
    if requested == "cpu":
        return "cpu"
    return "cuda" if available else "cpu"


def build_inputs(job: dict) -> dict:
    text = str(job.get("text") or "").strip()
    reference = str(job.get("reference") or "").strip()
    if not text:
        raise ValueError("缺少要合成的文字")
    if not reference or not Path(reference).is_file():
        raise ValueError("参考音频不存在，请重新上传")
    prompt_text = str(job.get("prompt_text") or "").strip()
    return {
        "text": text,
        "text_lang": str(job.get("text_lang") or "auto"),
        "ref_audio_path": reference,
        "prompt_text": prompt_text,
        "prompt_lang": str(job.get("prompt_lang") or "auto"),
        "top_k": int(job.get("top_k", 15)),
        "top_p": 1.0,
        "temperature": float(job.get("temperature", 1.0)),
        "text_split_method": "cut5",
        "batch_size": 1,
        "batch_threshold": 0.75,
        "split_bucket": True,
        "speed_factor": float(job.get("speed_factor", 1.0)),
        "fragment_interval": 0.3,
        "seed": int(job.get("seed", -1)),
        "parallel_infer": True,
        "repetition_penalty": float(job.get("repetition_penalty", 1.35)),
        "sample_steps": 32,
        "super_sampling": False,
        "streaming_mode": False,
        "return_fragment": False,
    }


def run_job(job: dict) -> None:
    checkout = Path(job["checkout"]).resolve()
    if not (checkout / "GPT_SoVITS" / "TTS_infer_pack" / "TTS.py").is_file():
        raise RuntimeError("GPT-SoVITS 推理代码不完整，请重新安装语音引擎")
    os.chdir(checkout)
    sys.path.insert(0, str(checkout / "GPT_SoVITS"))
    sys.path.insert(0, str(checkout))

    progress(12, "正在导入 GPT-SoVITS 推理引擎…")
    import numpy as np
    import soundfile as sf
    import torch
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config

    device = resolve_device(torch, job.get("device"))
    progress(20, "正在加载 GPT-SoVITS v2 模型…")
    # Upstream rewrites the tracked GPT_SoVITS/configs/tts_infer.yaml while
    # loading weights. Preserve the checkout exactly as it was found so the
    # installer's "clean working tree" check keeps passing after synthesis.
    config_file = checkout / "GPT_SoVITS" / "configs" / "tts_infer.yaml"
    original_config = config_file.read_bytes() if config_file.is_file() else None
    try:
        config = TTS_Config(build_configs(checkout, device))
        pipeline = TTS(config)

        progress(58, "模型已加载，正在克隆音色并合成语音…")
        result = None
        for sample_rate, audio in pipeline.run(build_inputs(job)):
            if audio is None:
                continue
            result = (sample_rate, audio)
    finally:
        if original_config is not None:
            try:
                if not config_file.is_file() or config_file.read_bytes() != original_config:
                    config_file.write_bytes(original_config)
            except OSError:
                traceback.print_exc()
    if result is None:
        raise RuntimeError("GPT-SoVITS 没有返回音频")
    sample_rate, audio = result
    data = np.asarray(audio)
    if data.size == 0:
        raise RuntimeError("GPT-SoVITS 生成的音频为空")
    if np.issubdtype(data.dtype, np.floating):
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        if peak <= 10.0:
            if peak > 1.0:
                data = data / peak * 0.98
            data = data * 32767.0
    data = np.ascontiguousarray(np.clip(data, -32768, 32767).astype(np.int16).reshape(-1))

    output = Path(job["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    progress(92, "正在写入 WAV 成品…")
    sf.write(str(output), data, int(sample_rate or SAMPLE_RATE), format="WAV", subtype="PCM_16")
    if not output.is_file() or output.stat().st_size <= 1024:
        raise RuntimeError("GPT-SoVITS 没有生成有效音频")
    progress(97, "GPT-SoVITS 合成完成")


def friendly_error(exc: Exception) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    low = message.lower()
    if "out of memory" in low:
        return "显存不足，请关闭其他占用显卡的任务后重试"
    if "no module named" in low:
        return "GPT-SoVITS 运行环境缺少依赖，请重新安装语音引擎"
    if "does not exist" in low and ("checkpoint" in low or "weight" in low or ".pth" in low or ".ckpt" in low):
        return "GPT-SoVITS 权重文件缺失，请在页面补全语音引擎"
    last = message.splitlines()[-1].strip()
    return last[:300]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GPT-SoVITS v2 隔离推理进程")
    parser.add_argument("job", type=Path, help="任务 JSON 文件")
    args = parser.parse_args(argv)
    try:
        job = json.loads(args.job.read_text(encoding="utf-8"))
        if not isinstance(job, dict):
            raise TypeError("任务文件格式错误")
        run_job(job)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # noqa: BLE001 - reported through the job protocol
        print(f"AUDIO_ERROR:{friendly_error(exc)}", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
