"""Isolated Qwen3-TTS voice-clone worker.

Runs inside ``extensions/audio-studio/qwen/.venv`` and is launched by
``audio_backend`` as a short-lived subprocess:

    python qwen_worker.py /tmp/job.json

Uses the pinned QwenLM/Qwen3-TTS package (Apache-2.0) with a locally verified
``Qwen3-TTS-12Hz-*-Base`` checkpoint. The first selected reference clip is
passed as ``ref_audio``. With a transcript the model runs in ICL mode; without
one it falls back to ``x_vector_only_mode`` (speaker embedding only).
Progress uses the shared ``AUDIO:<percent>:<message>`` protocol.
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

LANGUAGE_NAMES = {
    "auto": "Auto",
    "zh": "Chinese",
    "en": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "ru": "Russian",
    "pt": "Portuguese",
    "es": "Spanish",
    "it": "Italian",
}


def progress(percent: int, message: str) -> None:
    print(f"AUDIO:{max(0, min(100, int(percent)))}:{message}", flush=True)


def resolve_device(torch_module, requested: str | None) -> str:
    requested = (requested or "auto").strip().lower()
    available = bool(torch_module.cuda.is_available())
    if requested in {"auto", "cuda", "gpu"}:
        return "cuda:0" if available else "cpu"
    if requested.startswith("cuda"):
        return requested if available else "cpu"
    if requested == "cpu":
        return "cpu"
    return "cuda:0" if available else "cpu"


def build_request(job: dict) -> dict:
    text = str(job.get("text") or "").strip()
    reference = str(job.get("reference") or "").strip()
    model_dir = Path(str(job.get("model_dir") or ""))
    if not text:
        raise ValueError("缺少要合成的文字")
    if not reference or not Path(reference).is_file():
        raise ValueError("参考音频不存在，请重新上传")
    if not model_dir.is_dir():
        raise ValueError("Qwen3-TTS 权重目录不存在，请在页面补全语音引擎")
    lang_code = str(job.get("language") or "auto").lower()
    if lang_code not in LANGUAGE_NAMES:
        raise ValueError(f"Qwen3-TTS 不支持所选语言: {lang_code}")
    ref_text = str(job.get("ref_text") or "").strip()
    return {
        "text": text,
        "reference": reference,
        "model_dir": str(model_dir),
        "language": LANGUAGE_NAMES[lang_code],
        "ref_text": ref_text or None,
        "x_vector_only_mode": not bool(ref_text),
        "top_k": int(job.get("top_k", 50)),
        "temperature": float(job.get("temperature", 0.9)),
        "repetition_penalty": float(job.get("repetition_penalty", 1.05)),
        "seed": int(job.get("seed", -1)),
    }


def run_job(job: dict) -> None:
    request = build_request(job)
    progress(12, "正在导入 Qwen3-TTS 推理引擎…")
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    device = resolve_device(torch, job.get("device"))
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    progress(20, "正在加载 Qwen3-TTS 模型（首次加载需要一些时间）…")
    model = Qwen3TTSModel.from_pretrained(request["model_dir"], device_map=device, dtype=dtype)
    if request["seed"] >= 0:
        torch.manual_seed(request["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(request["seed"])
    # 12 Hz codec: 2048 tokens covers about 170 s. Scale the ceiling with text
    # length (the talker supports 32k positions) so long scripts are not cut.
    max_new_tokens = int(job.get("max_new_tokens") or 0)
    if max_new_tokens <= 0:
        max_new_tokens = max(2048, min(16384, len(request["text"]) * 12 + 1024))
    progress(58, "模型已加载，正在克隆音色并合成语音…")
    wavs, sample_rate = model.generate_voice_clone(
        text=request["text"],
        language=request["language"],
        ref_audio=request["reference"],
        ref_text=request["ref_text"],
        x_vector_only_mode=request["x_vector_only_mode"],
        do_sample=True,
        top_k=request["top_k"],
        top_p=1.0,
        temperature=request["temperature"],
        repetition_penalty=request["repetition_penalty"],
        max_new_tokens=max_new_tokens,
    )
    if not wavs:
        raise RuntimeError("Qwen3-TTS 没有返回音频")
    wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
    if wav.size == 0:
        raise RuntimeError("Qwen3-TTS 生成的音频为空")
    peak = float(np.max(np.abs(wav)))
    if peak > 1.0:
        wav = wav / peak
    output = Path(job["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    progress(92, "正在写入 WAV 成品…")
    sf.write(str(output), wav, int(sample_rate), format="WAV", subtype="PCM_16")
    if not output.is_file() or output.stat().st_size <= 1024:
        raise RuntimeError("Qwen3-TTS 没有生成有效音频")
    progress(97, "Qwen3-TTS 合成完成")


def friendly_error(exc: Exception) -> str:
    message = str(exc).strip() or exc.__class__.__name__
    low = message.lower()
    if "out of memory" in low:
        return "显存不足，请关闭其他占用显卡的任务后重试；也可在页面改用 Qwen3-TTS 0.6B"
    if "no module named" in low:
        return "Qwen3-TTS 运行环境缺少依赖，请重新安装语音引擎"
    if "does not exist" in low or "not found" in low or "no such file" in low:
        return "Qwen3-TTS 模型文件缺失，请在页面补全语音引擎"
    if "unsupported languages" in low:
        return "Qwen3-TTS 不支持所选语言，请更换目标语言"
    last = message.splitlines()[-1].strip()
    return last[:300]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Qwen3-TTS 隔离推理进程")
    parser.add_argument("job", type=Path, help="任务 JSON 文件")
    args = parser.parse_args(argv)
    try:
        job = json.loads(args.job.read_text(encoding="utf-8"))
        if not isinstance(job, dict):
            raise ValueError("任务文件格式错误")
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
