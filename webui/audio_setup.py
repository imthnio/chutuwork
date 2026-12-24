"""Install the isolated runtimes for 语音工坊 / GPT-SoVITS.

Three engines live side by side and never share a Python environment:

* GPT-SoVITS v2 (bilibili/GPT-SoVITS, MIT) — primary zero-shot voice cloning.
* VoxCPM2 (OpenBMB/VoxCPM, Apache-2.0) — optional multilingual cloning engine.
* RVC (RVC-Project, MIT) — timbre conversion with user-trained voices.

Run with the web environment's Python::

    python webui/audio_setup.py /path/to/workspace

The installer is idempotent. Every large download is verified before use and
kept outside Git. It never touches Krea 2, Musubi or the image-generation
environments. Progress lines use the ``AUDIO:<percent>:<message>`` protocol
consumed by the Voice Studio job runner.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

RVC_REPO_URL = "https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI.git"
RVC_COMMIT = "81eed5e8f68b6bed1789f682fe78cdd324495afc"
VOXCPM_VERSION = "2.0.3"
VOXCPM_MODEL_ID = "openbmb/VoxCPM2"
RVC_HF_REPO = "lj1995/VoiceConversionWebUI"

# Pin downloaded configuration as well as model weights.
RVC_ASSETS: dict[str, tuple[int, str | None]] = {
    "hubert_base/config.json": (1492, "0346950779dfb7f9316fa74ed846e2b8a22a08eedfdc5387b73f327cb1a4a7cf"),
    "hubert_base/preprocessor_config.json": (225, "7c1976a680fb7acc757cd36fb08eef878fa36c70b4c9d2d595df9c608bbbbf0e"),
    "hubert_base/pytorch_model.bin": (189206711, "cc8c20f4b90a520757260197a3ff2505705a7adbd20ad9eeaa4e1a9b38442ef5"),
    "rmvpe.pt": (181184272, "6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193"),
}
RVC_TRAIN_PRETRAINED: dict[str, dict[str, tuple[int, str]]] = {
    "40k": {
        "pretrained_v2/f0G40k.pth": (73106273, "3b2c44035e782c4b14ddc0bede9e2f4a724d025cd073f736d4f43708453adfcb"),
        "pretrained_v2/f0D40k.pth": (142875703, "6b6ab091e70801b28e3f41f335f2fc5f3f35c75b39ae2628d419644ec2b0fa09"),
    },
    "48k": {
        "pretrained_v2/f0G48k.pth": (75465569, "b5d51f589cc3632d4eae36a315b4179397695042edc01d15312e1bddc2b764a4"),
        "pretrained_v2/f0D48k.pth": (142875703, "2269b73c7a4cf34da09aea99274dabf99b2ddb8a42cbfb065fb3c0aa9a2fc748"),
    },
}
# Destinations relative to the RVC checkout's assets directory.
RVC_ASSET_TARGETS = {
    "hubert_base/config.json": "hubert_base/config.json",
    "hubert_base/preprocessor_config.json": "hubert_base/preprocessor_config.json",
    "hubert_base/pytorch_model.bin": "hubert_base/pytorch_model.bin",
    "rmvpe.pt": "rmvpe/rmvpe.pt",
}
VOXCPM_REV = "7936080b41163874f38610f46f438e2c0757f9fd"
VOXCPM_SHA256 = {
    "audiovae.pth": "94b5d51e107e0507d4acc976cfdadb64edd6fd06d1f751dadbf2fd1594274bf1",
    "config.json": "405f0dcd92f7feba6011ed4eac5c8d4f74cba9712f07fd5cfa3063bbdd95402c",
    "model.safetensors": "f7f964cfa9da23653baec6e6f7750719977ad944ed9f95fe52fe3a620506891d",
    "special_tokens_map.json": "068594063e37662c02b21acf42ebb334ef6a74fb810e68a2368f88f08351de76",
    "tokenization_voxcpm2.py": "84489ea32b6ee0cae22ed5480cacb6df85c46624c3119be9a2021c3649a12729",
    "tokenizer.json": "f8984687e4a92a3503d521396d454b7d68e9fdaab2a0288eb3536c7c1aa4bc20",
    "tokenizer_config.json": "e78a3ebb48a0b9437efd1823b6b726c823da89e49dd8bcc90c02419d9baa772b",
}
VOXCPM_MODEL_FILES: dict[str, int] = {
    "config.json": 1024,
    "model.safetensors": 4_000_000_000,
    "audiovae.pth": 300_000_000,
    "tokenizer.json": 1_000_000,
    "tokenizer_config.json": 1024,
    "special_tokens_map.json": 512,
    "tokenization_voxcpm2.py": 1024,
}

# Minimal dependency set required by RVC's official infer/cli.py. The WebUI
# (Gradio) dependencies are intentionally omitted from the isolated runtime.
RVC_PACKAGES = [
    "setuptools>=75,<81",
    "wheel>=0.45,<1",
    "packaging>=24",
    "numpy>=1.26.4,<2",
    "scipy>=1.13.1,<2",
    "soundfile>=0.13.0,<1",
    "librosa>=0.10.2,<0.11",
    "faiss-cpu>=1.13.0,<2",
    "praat-parselmouth>=0.4.5,<1",
    "transformers>=4.49.0,<4.50",
    "av>=15.1.0,<16",
    "ffmpeg-python>=0.2.0,<1",
    "einops>=0.8.0,<1",
    "tqdm>=4.67.0,<5",
    "PyYAML>=6.0.1",
    "tensorboard>=2.18,<3",
    "matplotlib>=3.9,<3.10",
]

TTS_PYTHON = "3.11"
RVC_PYTHON = "3.12"

# ---------------------------------------------------------------------------
# GPT-SoVITS v2 (primary engine)
# ---------------------------------------------------------------------------
SOVITS_REPO_URL = "https://github.com/bilibili/GPT-SoVITS.git"
# Pinned upstream main at the time of integration (2026-12-23).
SOVITS_COMMIT = "6d51ffceafbf240145619af4c92408a6e54b7924"
SOVITS_VERSION = "v2"
SOVITS_PYTHON = "3.11"
SOVITS_HF_REPO = "XXXXRT/GPT-SoVITS-Pretrained"
SOVITS_HF_REVISION = "0c47645e02a7bc3688d7b263b0042c81e3cd82cd"
SOVITS_G2PW_SIZE = 635212732  # uncompressed g2pW.onnx

# Files downloaded under <sovits>/GPT_SoVITS/ from the pinned Hugging Face
# revision. SHA-256 values are the LFS object ids published by that revision
# (small JSON files were hashed from the same revision).
SOVITS_PRETRAINED_FILES: dict[str, tuple[int, str]] = {
    "pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt": (
        155315150, "732f94e63b148066e24c7f9d2637f3374083e637635f07fbdb695dee20ddbe1f",
    ),
    "pretrained_models/gsv-v2final-pretrained/s2G2333k.pth": (
        106035259, "924fdccaa3c574bf139c25c9759aa1ed3b3f99e19a7c529ee996c2bc17663695",
    ),
    "pretrained_models/chinese-hubert-base/config.json": (
        1449, "c3e5060a1277e0f078cc6be9da4528a605dba6ece93018981fe2c820e5c7b103",
    ),
    "pretrained_models/chinese-hubert-base/preprocessor_config.json": (
        212, "dcd684124d06722947939d41ea6ae58dbf10968c60a11a29f23ddc602c64a29b",
    ),
    "pretrained_models/chinese-hubert-base/pytorch_model.bin": (
        188811417, "24164f129c66499d1346e2aa55f183250c223161ec2770c0da3d3b08cf432d3c",
    ),
    "pretrained_models/chinese-roberta-wwm-ext-large/config.json": (
        963, "3d57de2fd7e80d0e5c8ff194f0bbb6baa10df7e43fc262a0cc71298a78b0a3e5",
    ),
    "pretrained_models/chinese-roberta-wwm-ext-large/tokenizer.json": (
        268962, "173796956820ea27bd14f76bf28162607ff4254807e2948253eb5b46f5bb643b",
    ),
    "pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin": (
        651225145, "e53a693acc59ace251d143d068096ae0d7b79e4b1b503fa84c9dcf576448c1d8",
    ),
    "pretrained_models/fast_langdetect/lid.176.bin": (
        131266198, "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e",
    ),
    "pretrained_models/fast_langdetect/lid.176.ftz": (
        938013, "8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83",
    ),
}
# Lexicon archives: (archive name, size, sha256).
SOVITS_G2PW_ARCHIVE = ("G2PWModel.zip", 588856634, "46292be0374a49308069233cd5c147ae4c41806558e4781a2467a31a4d8099da")
SOVITS_NLTK_ARCHIVE = ("nltk_data.zip", 9924448, "eb3ec26ace3f9ccbb08a6d333e26f0941c47e230ece0717dc992bdb7e99808dd")
SOVITS_OPENJTALK_ARCHIVE = (
    "open_jtalk_dic_utf_8-1.11.tar.gz", 23646843,
    "fe6ba0e43542cef98339abdffd903e062008ea170b04e7e2a35da805902f382a",
)

# ---------------------------------------------------------------------------
# Qwen3-TTS (Alibaba Qwen, Apache-2.0) — optional third cloning engine
# ---------------------------------------------------------------------------
QWEN_REPO_URL = "https://github.com/QwenLM/Qwen3-TTS.git"
QWEN_COMMIT = "022e286b98fbec7e1e916cb940cdf532cd9f488e"
QWEN_PYTHON = "3.12"
# Shared small-file hashes are identical across both Base revisions.
_QWEN_HASHES = {
    "generation_config.json": (245, "f1b90b4513f3b34c62851049e2492d7b4c5940daf1276f89c82b8ef04127f3aa"),
    "merges.txt": (1671839, "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
    "preprocessor_config.json": (127, "efdde1022ea9d76928bf7a9cd53139138f5ba2e466e837f08f6105ab1af1c119"),
    "speech_tokenizer/config.json": (2336, "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167"),
    "speech_tokenizer/configuration.json": (76, "6bc26d64eb5024b4d1dab5a52371958b429256d6c9d59787f1f5294a54e0cebd"),
    "speech_tokenizer/preprocessor_config.json": (234, "fcb3805e597e786d4067706e602f6688524640f8d3396790e2e09b5942fcbdfb"),
    "tokenizer_config.json": (7344, "dc3c31c3bdaedd5016382bb3cbe07323026775ad51f5a4fb564505992ae4a670"),
    "vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
}
QWEN_MODELS: dict[str, dict] = {
    "0.6B": {
        "repo": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        "revision": "5d83992436eae1d760afd27aff78a71d676296fc",
        "dir": "Qwen3-TTS-12Hz-0.6B-Base",
        "files": {
            "config.json": (4494, "2e714c787c8edb98b05432685cddb634add2de4d4e645f653d68251ef72ba011"),
            "model.safetensors": (1829344272, "180b3b10eb1c9f1b4db7806d5475bae3071c0243c299d49926bab1da3b6946f6"),
            "speech_tokenizer/model.safetensors": (682293092, "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"),
            **_QWEN_HASHES,
        },
        "download_size": 2516106051,
    },
    "1.7B": {
        "repo": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "revision": "fd4b254389122332181a7c3db7f27e918eec64e3",
        "dir": "Qwen3-TTS-12Hz-1.7B-Base",
        "files": {
            "config.json": (4494, "b4f01752d15a488abde3e1ab44723ae4f4b9e68a4037257b098b3737893cc1f9"),
            "model.safetensors": (3857413744, "38fc7fc51c5e776e840414b6fd443962e9411b9654888fd7913e4da643cb857c"),
            "speech_tokenizer/model.safetensors": (682293092, "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258"),
            **_QWEN_HASHES,
        },
        "download_size": 4544229700,
    },
}
QWEN_DEFAULT_MODEL = "0.6B"
QWEN_PACKAGES = [
    "transformers==4.57.3", "accelerate==1.12.0", "librosa", "soundfile", "sox", "onnxruntime", "einops",
]


def progress(percent: int, message: str, *, est_bytes: int = 0) -> None:
    print(f"AUDIO:{max(0, min(100, int(percent)))}:{message}", flush=True)
    if est_bytes > 0:
        print(f"AUDIO_EST:{int(est_bytes)}", flush=True)


def studio_dir(root: Path) -> Path:
    """Directory for isolated audio runtimes, weights and their markers."""
    configured = os.getenv("AUDIO_STUDIO_DIR")
    return (Path(configured).expanduser() if configured else root / "extensions" / "audio-studio").absolute()


def tts_dir(work: Path) -> Path:
    return work / "tts"


def tts_python(work: Path) -> Path:
    return tts_dir(work) / ".venv" / "bin" / "python"


def rvc_dir(work: Path) -> Path:
    return work / "rvc"


def rvc_python(work: Path) -> Path:
    return rvc_dir(work) / ".venv" / "bin" / "python"


def default_model_dir(work: Path) -> Path:
    configured = os.getenv("VOXCPM_MODEL_DIR")
    return Path(configured).expanduser().absolute() if configured else work / "models" / "VoxCPM2"


def model_dir_ready(path: Path) -> bool:
    try:
        for name, minimum in VOXCPM_MODEL_FILES.items():
            file = path / name
            if file.is_symlink() or not file.is_file() or file.stat().st_size < minimum:
                return False
        return True
    except OSError:
        return False


def _model_stamp(directory: Path) -> dict:
    files = {}
    for name in VOXCPM_SHA256:
        stat = (directory / name).stat()
        files[name] = [stat.st_ino, stat.st_mtime_ns, stat.st_size]
    return {"revision": VOXCPM_REV, "files": files}


def tts_model_ready(directory: Path) -> bool:
    if not model_dir_ready(directory):
        return False
    if os.getenv("VOXCPM_MODEL_DIR"):
        return True
    try:
        return json.loads((directory / ".verified.json").read_text()) == _model_stamp(directory)
    except (OSError, ValueError):
        return False


def _runtime_marker_ok(work: Path, marker: str, python: Path, extra: Path | None = None) -> bool:
    try:
        if not python.is_file() or not os.access(python, os.X_OK) or not (work / marker).is_file():
            return False
        info = json.loads((work / marker).read_text(encoding="utf-8"))
        if not isinstance(info, dict):
            return False
        if extra is None:
            return info.get("version") == VOXCPM_VERSION
        return info.get("commit") == RVC_COMMIT and extra.is_file()
    except (OSError, ValueError):
        return False


def tts_runtime_ready(work: Path) -> bool:
    return _runtime_marker_ok(work, "tts/.ready", tts_python(work))


def rvc_runtime_ready(work: Path) -> bool:
    return _runtime_marker_ok(work, "rvc/.ready", rvc_python(work), rvc_dir(work) / "infer" / "cli.py")


def rvc_assets_ready(work: Path) -> bool:
    assets = rvc_dir(work) / "assets"
    try:
        for key, (size, _) in RVC_ASSETS.items():
            file = assets / RVC_ASSET_TARGETS[key]
            if file.is_symlink() or not file.is_file() or file.stat().st_size != size:
                return False
        return True
    except OSError:
        return False


def sovits_dir(work: Path) -> Path:
    return work / "sovits"


def sovits_python(work: Path) -> Path:
    return sovits_dir(work) / ".venv" / "bin" / "python"


def sovits_runtime_ready(work: Path) -> bool:
    try:
        python = sovits_python(work)
        if not python.is_file() or not os.access(python, os.X_OK):
            return False
        if not (sovits_dir(work) / "GPT_SoVITS" / "TTS_infer_pack" / "TTS.py").is_file():
            return False
        info = json.loads((work / "sovits" / ".ready").read_text(encoding="utf-8"))
        return (
            isinstance(info, dict) and info.get("engine") == "sovits"
            and info.get("version") == SOVITS_VERSION and info.get("commit") == SOVITS_COMMIT
        )
    except (OSError, ValueError):
        return False


def sovits_core_assets_ready(work: Path) -> bool:
    """Cheap stat-only probe used by the status endpoint."""
    base = sovits_dir(work)
    checkout = base / "GPT_SoVITS"
    try:
        for name, (size, _) in SOVITS_PRETRAINED_FILES.items():
            file = checkout / name
            if file.is_symlink() or not file.is_file() or file.stat().st_size != size:
                return False
        onnx = checkout / "text" / "G2PWModel" / "g2pW.onnx"
        if onnx.is_symlink() or not onnx.is_file() or onnx.stat().st_size != SOVITS_G2PW_SIZE:
            return False
        if not (checkout / "text" / "G2PWModel" / "config.py").is_file():
            return False
        venv = base / ".venv"
        if not (venv / "nltk_data" / "corpora" / "cmudict" / "cmudict").is_file():
            return False
        site = list((venv / "lib").glob("python*/site-packages"))
        if not site:
            return False
        dic = site[0] / "pyopenjtalk" / "open_jtalk_dic_utf_8-1.11" / "sys.dic"
        return not (dic.is_symlink() or not dic.is_file() or dic.stat().st_size <= 0)
    except OSError:
        return False


def sovits_assets_ready(work: Path) -> bool:
    return sovits_core_assets_ready(work) and (sovits_dir(work) / ".assets.ready").is_file()


def qwen_dir(work: Path) -> Path:
    return work / "qwen"


def qwen_python(work: Path) -> Path:
    return qwen_dir(work) / ".venv" / "bin" / "python"


def qwen_model_dir(work: Path, tag: str = QWEN_DEFAULT_MODEL) -> Path:
    spec = QWEN_MODELS.get(tag)
    if spec is None:
        raise RuntimeError(f"未知的 Qwen3-TTS 模型规格: {tag}")
    return work / "models" / spec["dir"]


def qwen_runtime_ready(work: Path) -> bool:
    try:
        python = qwen_python(work)
        if not python.is_file() or not os.access(python, os.X_OK):
            return False
        if not (qwen_dir(work) / "qwen_tts" / "__init__.py").is_file():
            return False
        info = json.loads((qwen_dir(work) / ".ready").read_text(encoding="utf-8"))
        return isinstance(info, dict) and info.get("engine") == "qwen" and info.get("commit") == QWEN_COMMIT
    except (OSError, ValueError):
        return False


def qwen_model_bad(work: Path, tag: str, *, full: bool) -> list[str]:
    spec = QWEN_MODELS.get(tag)
    if spec is None:
        return []
    directory = qwen_model_dir(work, tag)
    bad: list[str] = []
    for name, (size, digest) in spec["files"].items():
        file = directory / name
        try:
            if (
                file.is_symlink() or not file.is_file() or file.stat().st_size != size
                or (full and _sha256(file) != digest)
            ):
                bad.append(name)
        except OSError:
            bad.append(name)
    return bad


def qwen_model_ready(work: Path, tag: str = QWEN_DEFAULT_MODEL) -> bool:
    return bool(QWEN_MODELS.get(tag)) and not qwen_model_bad(work, tag, full=False)


def qwen_assets_ready(work: Path) -> bool:
    return qwen_model_ready(work, QWEN_DEFAULT_MODEL)


def _read_sources(root: Path) -> dict[str, str]:
    try:
        value = json.loads((root / "config" / "download-sources.local.json").read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _pip_index(root: Path) -> str:
    return os.getenv("PIP_INDEX_URL") or _read_sources(root).get("pip_index_url") or "https://pypi.org/simple"


def _torch_index(root: Path) -> str:
    return (
        os.getenv("AUDIO_TORCH_INDEX")
        or os.getenv("PYTORCH_INDEX_URL")
        or _read_sources(root).get("pytorch_index_url")
        or "https://download.pytorch.org/whl/cu128"
    )


def _hf_endpoints(root: Path) -> list[str]:
    seen: list[str] = []
    for value in (
        os.getenv("AUDIO_HF_ENDPOINT"),
        os.getenv("HF_ENDPOINT"),
        _read_sources(root).get("hf_endpoint"),
        "https://huggingface.co",
        "https://hf-mirror.com",
    ):
        if value:
            endpoint = str(value).rstrip("/")
            if endpoint not in seen:
                seen.append(endpoint)
    return seen


def _find_uv() -> str | None:
    configured = os.getenv("UV_BIN")
    candidates = [configured, shutil.which("uv"), str(Path(sys.executable).with_name("uv"))]
    for item in candidates:
        if item and Path(item).is_file():
            return item
    return None


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None, label: str = "") -> None:
    printable = " ".join(cmd[:4])
    print(f"[语音引擎] {label or printable}", flush=True)
    result = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=False)
    if result.returncode:
        raise RuntimeError(f"{label or printable} 失败（退出码 {result.returncode}）")


def _create_venv(venv: Path, version: str) -> None:
    if (venv / "bin" / "python").is_file():
        return
    uv = _find_uv()
    venv.parent.mkdir(parents=True, exist_ok=True)
    if uv:
        _run([uv, "venv", "--python", version, str(venv)], label=f"创建 Python {version} 隔离环境")
    else:
        interpreter = shutil.which("python" + version)
        if not interpreter:
            raise RuntimeError(f"未找到 Python {version}，请安装 uv 或对应版本的 Python")
        _run([interpreter, "-m", "venv", str(venv)], label=f"创建 Python {version} 隔离环境")


def _pip_install(python: Path, packages: list[str], index: str | None, *, extra: str | None = None) -> None:
    uv = _find_uv()
    if uv:
        cmd = [uv, "pip", "install", "--python", str(python)]
        if index:
            cmd += ["--index-url", index]
        if extra:
            cmd += ["--extra-index-url", extra]
        cmd += packages
    else:
        cmd = [str(python), "-m", "pip", "install"]
        if index:
            cmd += ["--index-url", index]
        if extra:
            cmd += ["--extra-index-url", extra]
        cmd += packages
    _run(cmd, label="安装依赖: " + " ".join(p.split("==")[0] for p in packages[:4]))


def _verify_python(python: Path, code: str, *, cwd: Path | None = None, label: str = "核对运行环境") -> None:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    _run([str(python), "-c", code], cwd=cwd, env=env, label=label)


def _write_marker(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _git_checkout_rvc(dest: Path, root: Path) -> None:
    if dest.is_symlink():
        raise RuntimeError("RVC 目录不能是链接")
    if (dest / ".git").is_dir():
        _run(["git", "-C", str(dest), "diff", "--quiet", "HEAD", "--"], label="检查 RVC 本地修改（有修改时保留目录并停止）")
        try:
            _run(["git", "-C", str(dest), "cat-file", "-e", f"{RVC_COMMIT}^{{commit}}"], label="检查 RVC 版本")
        except RuntimeError:
            pass
        else:
            _run(["git", "-C", str(dest), "checkout", "--detach", RVC_COMMIT], label="切换到固定版本 RVC")
            if (dest / "infer" / "cli.py").is_file():
                return
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError("已有 RVC 目录无法确认版本，已保留原文件。请备份后移开该目录再安装。")
    configured = os.getenv("AUDIO_RVC_REPO_URL")
    urls = [configured] if configured else []
    urls += [RVC_REPO_URL, "https://gh-proxy.com/" + RVC_REPO_URL, "https://hk.gh-proxy.com/" + RVC_REPO_URL]
    errors: list[str] = []
    for url in dict.fromkeys(urls):
        tmp = Path(tempfile.mkdtemp(prefix=".rvc-clone-", dir=str(dest.parent)))
        try:
            _run(["git", "init", "-q", str(tmp)], label="初始化 RVC 代码目录")
            _run(["git", "-C", str(tmp), "remote", "add", "origin", url], label="配置 RVC 下载源")
            env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
            _run(["git", "-C", str(tmp), "fetch", "--depth", "1", "origin", RVC_COMMIT], env=env, label="下载 RVC 推理代码")
            _run(["git", "-C", str(tmp), "checkout", "-q", "--detach", RVC_COMMIT], label="检出 RVC 固定版本")
            if not (tmp / "infer" / "cli.py").is_file():
                raise RuntimeError("缺少 RVC 推理入口")
            if dest.exists():
                dest.rmdir()
            tmp.replace(dest)
            return
        except RuntimeError as exc:
            errors.append(str(exc))
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
    raise RuntimeError("无法获取 RVC 代码，请检查 GitHub 网络或设置 AUDIO_RVC_REPO_URL。" + "；".join(errors[:2]))


def _git_checkout_sovits(dest: Path, root: Path) -> None:
    """Fetch the pinned GPT-SoVITS revision without touching user modifications."""
    if dest.is_symlink():
        raise RuntimeError("GPT-SoVITS 目录不能是链接")
    entry = dest / "GPT_SoVITS" / "TTS_infer_pack" / "TTS.py"
    if (dest / ".git").is_dir():
        # Upstream rewrites tts_infer.yaml on every model load; that generated
        # file is restored by the worker and excluded from the cleanliness check.
        _run([
            "git", "-C", str(dest), "diff", "--quiet", "HEAD", "--", ".",
            ":(exclude)GPT_SoVITS/configs/tts_infer.yaml",
        ], label="检查 GPT-SoVITS 本地修改（有修改时保留目录并停止）")
        try:
            _run(["git", "-C", str(dest), "cat-file", "-e", f"{SOVITS_COMMIT}^{{commit}}"], label="检查 GPT-SoVITS 版本")
        except RuntimeError:
            pass
        else:
            _run(["git", "-C", str(dest), "checkout", "HEAD", "--", "GPT_SoVITS/configs/tts_infer.yaml"], label="恢复 GPT-SoVITS 生成的默认配置")
            _run(["git", "-C", str(dest), "checkout", "--detach", SOVITS_COMMIT], label="切换到固定版本 GPT-SoVITS")
            if entry.is_file():
                return
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError("已有 GPT-SoVITS 目录无法确认版本，已保留原文件。请备份后移开该目录再安装。")
    configured = os.getenv("AUDIO_SOVITS_REPO_URL")
    urls = [configured] if configured else []
    urls += [SOVITS_REPO_URL, "https://gh-proxy.com/" + SOVITS_REPO_URL, "https://hk.gh-proxy.com/" + SOVITS_REPO_URL]
    errors: list[str] = []
    for url in dict.fromkeys(urls):
        tmp = Path(tempfile.mkdtemp(prefix=".sovits-clone-", dir=str(dest.parent)))
        try:
            _run(["git", "init", "-q", str(tmp)], label="初始化 GPT-SoVITS 代码目录")
            _run(["git", "-C", str(tmp), "remote", "add", "origin", url], label="配置 GPT-SoVITS 下载源")
            env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
            _run(["git", "-C", str(tmp), "fetch", "--depth", "1", "origin", SOVITS_COMMIT], env=env, label="下载 GPT-SoVITS 推理代码")
            _run(["git", "-C", str(tmp), "checkout", "-q", "--detach", SOVITS_COMMIT], label="检出 GPT-SoVITS 固定版本")
            if not (tmp / "GPT_SoVITS" / "TTS_infer_pack" / "TTS.py").is_file():
                raise RuntimeError("缺少 GPT-SoVITS 推理入口")
            if dest.exists():
                dest.rmdir()
            tmp.replace(dest)
            return
        except RuntimeError as exc:
            errors.append(str(exc))
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
    raise RuntimeError("无法获取 GPT-SoVITS 代码，请检查 GitHub 网络或设置 AUDIO_SOVITS_REPO_URL。" + "；".join(errors[:2]))


def _git_checkout_qwen(dest: Path, root: Path) -> None:
    """Fetch the pinned Qwen3-TTS revision without touching user modifications."""
    if dest.is_symlink():
        raise RuntimeError("Qwen3-TTS 目录不能是链接")
    entry = dest / "qwen_tts" / "__init__.py"
    if (dest / ".git").is_dir():
        _run(["git", "-C", str(dest), "diff", "--quiet", "HEAD", "--"], label="检查 Qwen3-TTS 本地修改（有修改时保留目录并停止）")
        try:
            _run(["git", "-C", str(dest), "cat-file", "-e", f"{QWEN_COMMIT}^{{commit}}"], label="检查 Qwen3-TTS 版本")
        except RuntimeError:
            pass
        else:
            _run(["git", "-C", str(dest), "checkout", "--detach", QWEN_COMMIT], label="切换到固定版本 Qwen3-TTS")
            if entry.is_file():
                return
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError("已有 Qwen3-TTS 目录无法确认版本，已保留原文件。请备份后移开该目录再安装。")
    configured = os.getenv("AUDIO_QWEN_REPO_URL")
    urls = [configured] if configured else []
    urls += [QWEN_REPO_URL, "https://gh-proxy.com/" + QWEN_REPO_URL, "https://hk.gh-proxy.com/" + QWEN_REPO_URL]
    errors: list[str] = []
    for url in dict.fromkeys(urls):
        tmp = Path(tempfile.mkdtemp(prefix=".qwen-clone-", dir=str(dest.parent)))
        try:
            _run(["git", "init", "-q", str(tmp)], label="初始化 Qwen3-TTS 代码目录")
            _run(["git", "-C", str(tmp), "remote", "add", "origin", url], label="配置 Qwen3-TTS 下载源")
            env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
            _run(["git", "-C", str(tmp), "fetch", "--depth", "1", "origin", QWEN_COMMIT], env=env, label="下载 Qwen3-TTS 推理代码")
            _run(["git", "-C", str(tmp), "checkout", "-q", "--detach", QWEN_COMMIT], label="检出 Qwen3-TTS 固定版本")
            if not (tmp / "qwen_tts" / "__init__.py").is_file():
                raise RuntimeError("缺少 Qwen3-TTS 推理入口")
            if dest.exists():
                dest.rmdir()
            tmp.replace(dest)
            return
        except RuntimeError as exc:
            errors.append(str(exc))
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
    raise RuntimeError("无法获取 Qwen3-TTS 代码，请检查 GitHub 网络或设置 AUDIO_QWEN_REPO_URL。" + "；".join(errors[:2]))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_verified(url: str, dest: Path, size: int, sha256: str | None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if part.is_symlink():
        part.unlink()
    request = urllib.request.Request(url, headers={"User-Agent": "ChuX-Audio-Studio/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response, part.open("wb") as target:
        while True:
            block = response.read(min(1024 * 1024, size - target.tell() + 1))
            if target.tell() + len(block) > size:
                part.unlink(missing_ok=True)
                raise RuntimeError(f"下载大小超出预期: {dest.name}")
            if not block:
                break
            target.write(block)
    if part.stat().st_size != size:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"下载大小不符: {dest.name}")
    if sha256 and _sha256(part) != sha256:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"文件校验失败: {dest.name}")
    part.replace(dest)


def _safe_extract_zip(archive: Path, dest: Path) -> None:
    """Extract a trusted upstream archive, rejecting path traversal and links."""
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            target = (root / info.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"压缩包包含非法路径: {info.filename}")
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise RuntimeError(f"压缩包包含链接: {info.filename}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink, 1024 * 1024)


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle.getmembers():
            target = (root / member.name).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError(f"压缩包包含非法路径: {member.name}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise RuntimeError(f"压缩包包含不支持的文件类型: {member.name}")
            source = bundle.extractfile(member)
            if source is None:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink, 1024 * 1024)


def _sovits_archive(root: Path, work: Path, spec: tuple[str, int, str]) -> Path:
    """Download one pinned lexicon archive, verifying size and SHA-256."""
    name, size, digest = spec
    cache = sovits_dir(work) / ".downloads"
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / name
    try:
        if archive.is_file() and not archive.is_symlink() and archive.stat().st_size == size and _sha256(archive) == digest:
            return archive
    except OSError:
        pass
    errors = []
    for endpoint in _hf_endpoints(root):
        try:
            print(f"[语音引擎] 下载 GPT-SoVITS 资源 {name} ({size / 1024**2:.1f} MiB)", flush=True)
            print(f"AUDIO_EST:{int(size)}", flush=True)
            _download_verified(f"{endpoint}/{SOVITS_HF_REPO}/resolve/{SOVITS_HF_REVISION}/{name}", archive, size, digest)
            return archive
        except (OSError, urllib.error.URLError, RuntimeError) as exc:
            errors.append(str(exc))
    raise RuntimeError(f"无法下载 GPT-SoVITS 资源 {name}，请检查网络或 HF_ENDPOINT。" + "；".join(errors[:2]))


def _install_sovits_lexicons(root: Path, work: Path) -> None:
    """Install G2PW (polyphone ONNX), NLTK tagger data and the Open JTalk dictionary."""
    base = sovits_dir(work)
    checkout = base / "GPT_SoVITS"
    text_dir = checkout / "text"
    venv = base / ".venv"
    # 1) G2PWModel -> <checkout>/GPT_SoVITS/text/G2PWModel
    g2pw = text_dir / "G2PWModel"
    onnx = g2pw / "g2pW.onnx"
    if not (g2pw / "config.py").is_file() or not onnx.is_file() or onnx.stat().st_size != SOVITS_G2PW_SIZE:
        archive = _sovits_archive(root, work, SOVITS_G2PW_ARCHIVE)
        progress(76, "正在解压 GPT-SoVITS 中文多音字模型 G2PW")
        _safe_extract_zip(archive, text_dir)
        if not onnx.is_file() or onnx.stat().st_size != SOVITS_G2PW_SIZE:
            raise RuntimeError("G2PWModel 解压后校验失败，请重试安装")
        archive.unlink(missing_ok=True)
    else:
        print("[语音引擎] G2PW 模型已存在，跳过下载", flush=True)
    # 2) nltk_data -> <venv>/nltk_data
    nltk_marker = venv / "nltk_data" / "corpora" / "cmudict" / "cmudict"
    if not nltk_marker.is_file():
        archive = _sovits_archive(root, work, SOVITS_NLTK_ARCHIVE)
        progress(77, "正在解压 GPT-SoVITS 英文分词数据 NLTK")
        _safe_extract_zip(archive, venv)
        if not nltk_marker.is_file():
            raise RuntimeError("NLTK 数据解压后校验失败，请重试安装")
        archive.unlink(missing_ok=True)
    else:
        print("[语音引擎] NLTK 数据已存在，跳过下载", flush=True)
    # 3) open_jtalk_dic_utf_8-1.11 -> pyopenjtalk package directory
    site = list((venv / "lib").glob("python*/site-packages"))
    package = site[0] / "pyopenjtalk" if site else None
    if package is None or not package.is_dir():
        raise RuntimeError("未找到隔离环境中的 pyopenjtalk，请重新安装 GPT-SoVITS 运行环境")
    dic = package / "open_jtalk_dic_utf_8-1.11" / "sys.dic"
    if not dic.is_file() or dic.stat().st_size <= 0:
        archive = _sovits_archive(root, work, SOVITS_OPENJTALK_ARCHIVE)
        progress(78, "正在解压 GPT-SoVITS 日文分词词典 Open JTalk")
        _safe_extract_tar(archive, package)
        if not dic.is_file() or dic.stat().st_size <= 0:
            raise RuntimeError("Open JTalk 词典解压后校验失败，请重试安装")
        archive.unlink(missing_ok=True)
    else:
        print("[语音引擎] Open JTalk 词典已存在，跳过下载", flush=True)


def _sovits_pretrained_bad(directory: Path, *, full: bool) -> list[str]:
    bad: list[str] = []
    for name, (size, digest) in SOVITS_PRETRAINED_FILES.items():
        file = directory / "GPT_SoVITS" / name
        try:
            if (
                file.is_symlink() or not file.is_file() or file.stat().st_size != size
                or (full and _sha256(file) != digest)
            ):
                bad.append(name)
        except OSError:
            bad.append(name)
    return bad


def _download_sovits_pretrained(root: Path, work: Path) -> None:
    """Fetch only the v2 inference files (about 1.2 GiB) with full SHA-256 checks."""
    directory = sovits_dir(work)
    python = sovits_python(work)
    if not python.is_file():
        raise RuntimeError("GPT-SoVITS 运行环境尚未安装，请先安装语音引擎")
    if not _sovits_pretrained_bad(directory, full=True):
        print("[语音引擎] GPT-SoVITS v2 权重已存在并通过校验，跳过下载", flush=True)
        return
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1", HF_HUB_DISABLE_TELEMETRY="1")
    code = (
        "import os\nfrom huggingface_hub import snapshot_download\n"
        f"snapshot_download(repo_id={SOVITS_HF_REPO!r}, revision={SOVITS_HF_REVISION!r}, "
        f"local_dir={str(directory / 'GPT_SoVITS')!r}, allow_patterns={list(SOVITS_PRETRAINED_FILES)!r}, "
        "force_download=bool(int(os.environ.get('AUDIO_REDOWNLOAD', '0'))))\n"
    )
    errors: list[str] = []
    for endpoint in _hf_endpoints(root):
        bad = _sovits_pretrained_bad(directory, full=True)
        if not bad:
            break
        for name in bad:
            target = directory / "GPT_SoVITS" / name
            if target.is_file() or target.is_symlink():
                target.unlink()
        progress(
            80,
            "正在下载 GPT-SoVITS v2 权重（约 1.2 GB，可断点续传）",
            est_bytes=sum(SOVITS_PRETRAINED_FILES[name][0] for name in bad),
        )
        try:
            _run([str(python), "-c", code], env=dict(env, HF_ENDPOINT=endpoint), label="下载 GPT-SoVITS v2 权重")
        except RuntimeError as exc:
            errors.append(str(exc))
    bad = _sovits_pretrained_bad(directory, full=True)
    if bad:
        for name in bad:
            target = directory / "GPT_SoVITS" / name
            if target.is_file() or target.is_symlink():
                target.unlink()
        raise RuntimeError("GPT-SoVITS 权重下载或 SHA-256 校验失败，请重试安装。" + ("；".join(errors[:1]) if errors else ""))


def _install_sovits_assets(root: Path, work: Path) -> None:
    """Complete or verify GPT-SoVITS lexicons and pretrained weights only."""
    _install_sovits_lexicons(root, work)
    _download_sovits_pretrained(root, work)
    _write_marker(sovits_dir(work) / ".assets.ready", {
        "engine": "sovits", "version": SOVITS_VERSION, "revision": SOVITS_HF_REVISION, "created": time.time(),
    })
    progress(84, "GPT-SoVITS 模型与词法资源已就绪")


def _download_qwen_model(root: Path, work: Path, tag: str = QWEN_DEFAULT_MODEL) -> None:
    """Download one pinned Qwen3-TTS Base checkpoint with full SHA-256 checks."""
    spec = QWEN_MODELS.get(tag)
    if spec is None:
        raise RuntimeError(f"未知的 Qwen3-TTS 模型规格: {tag}")
    python = qwen_python(work)
    if not python.is_file():
        raise RuntimeError("Qwen3-TTS 运行环境尚未安装，请先安装语音引擎")
    if not qwen_model_bad(work, tag, full=True):
        print(f"[语音引擎] Qwen3-TTS {tag} 权重已存在并通过校验，跳过下载", flush=True)
        return
    directory = qwen_model_dir(work, tag)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1", HF_HUB_DISABLE_TELEMETRY="1")
    code = (
        "import os\nfrom huggingface_hub import snapshot_download\n"
        f"snapshot_download(repo_id={spec['repo']!r}, revision={spec['revision']!r}, "
        f"local_dir={str(directory)!r}, allow_patterns={list(spec['files'])!r}, "
        "force_download=bool(int(os.environ.get('AUDIO_REDOWNLOAD', '0'))))\n"
    )
    errors: list[str] = []
    for endpoint in _hf_endpoints(root):
        bad = qwen_model_bad(work, tag, full=True)
        if not bad:
            break
        for name in bad:
            target = directory / name
            if target.is_file() or target.is_symlink():
                target.unlink()
        progress(
            98,
            f"正在下载 Qwen3-TTS {tag} 权重（约 {spec['download_size'] / 1024**3:.1f} GB，可断点续传）",
            est_bytes=sum(spec["files"][name][0] for name in bad if name in spec["files"]) or spec["download_size"],
        )
        try:
            _run([str(python), "-c", code], env=dict(env, HF_ENDPOINT=endpoint), label=f"下载 Qwen3-TTS {tag} 权重")
        except RuntimeError as exc:
            errors.append(str(exc))
    bad = qwen_model_bad(work, tag, full=True)
    if bad:
        for name in bad:
            target = directory / name
            if target.is_file() or target.is_symlink():
                target.unlink()
        raise RuntimeError(f"Qwen3-TTS {tag} 权重下载或 SHA-256 校验失败，请重试安装。" + ("；".join(errors[:1]) if errors else ""))
    _write_marker(directory / ".verified.json", {
        "engine": "qwen", "model": tag, "revision": spec["revision"], "created": time.time(),
    })
    progress(99, f"Qwen3-TTS {tag} 权重已就绪")


def _install_qwen(root: Path, work: Path, *, force: bool) -> None:
    directory = qwen_dir(work)
    directory.mkdir(parents=True, exist_ok=True)
    progress(88, "正在下载 Qwen3-TTS 推理代码（QwenLM/Qwen3-TTS）")
    _git_checkout_qwen(directory, root)
    if force and (directory / ".venv").exists():
        shutil.rmtree(directory / ".venv")
    python = qwen_python(work)
    (directory / ".ready").unlink(missing_ok=True)
    _create_venv(directory / ".venv", QWEN_PYTHON)
    pip_index = _pip_index(root)
    torch_index = _torch_index(root)
    progress(91, "正在安装 Qwen3-TTS 的 PyTorch 运行环境（CUDA 12.8）", est_bytes=2800 * 1024**2)
    _pip_install(python, ["torch==2.8.0+cu128", "torchaudio==2.8.0+cu128"], pip_index, extra=torch_index)
    progress(94, "正在安装 Qwen3-TTS 推理依赖", est_bytes=250 * 1024**2)
    _pip_install(python, QWEN_PACKAGES, pip_index)
    uv = _find_uv()
    if uv:
        cmd = [uv, "pip", "install", "--python", str(python), "--index-url", pip_index, "--no-deps", str(directory)]
    else:
        cmd = [str(python), "-m", "pip", "install", "--index-url", pip_index, "--no-deps", str(directory)]
    _run(cmd, label="安装 Qwen3-TTS 包（固定提交）")
    progress(97, "正在校验 Qwen3-TTS 推理环境")
    _verify_python(
        python,
        "import torch, torchaudio, transformers, accelerate, soundfile, librosa, onnxruntime, einops\n"
        "from qwen_tts import Qwen3TTSModel\n"
        "assert torch.__version__ == torchaudio.__version__\n"
        "print('qwen3-tts', torch.__version__, transformers.__version__, accelerate.__version__)\n",
        cwd=directory, label="校验 Qwen3-TTS 推理环境",
    )
    _write_marker(directory / ".ready", {
        "engine": "qwen", "commit": QWEN_COMMIT, "python": str(python), "created": time.time(),
    })


def _install_rvc_train_assets(root: Path, work: Path, sr: str = "40k") -> None:
    """Ensure tensorboard and RVC v2 pretrained G/D base checkpoints are ready for voice training."""
    if sr not in RVC_TRAIN_PRETRAINED:
        raise RuntimeError(f"不支持的 RVC 训练采样率: {sr}")
    directory = rvc_dir(work)
    python = rvc_python(work)
    if not python.is_file():
        raise RuntimeError("RVC 运行环境尚未安装，请先安装语音引擎")
    check = subprocess.run(
        [str(python), "-c", "import tensorboard, matplotlib"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )
    if check.returncode != 0:
        progress(4, "正在补装 RVC 训练依赖（tensorboard / matplotlib）", est_bytes=25 * 1024**2)
        _pip_install(python, ["numpy>=1.26.4,<2", "tensorboard>=2.18,<3", "matplotlib>=3.9,<3.10"], _pip_index(root))
    assets = directory / "assets"
    specs = RVC_TRAIN_PRETRAINED[sr]
    for idx, (key, (size, sha256)) in enumerate(specs.items(), start=1):
        target = assets / key
        try:
            if (
                target.is_file() and not target.is_symlink() and target.stat().st_size == size
                and _sha256(target) == sha256
            ):
                continue
        except OSError:
            pass
        progress(5 + idx * 2, f"正在下载 RVC 训练底模 {Path(key).name}（{size / 1024**2:.0f} MiB）", est_bytes=size)
        errors = []
        for endpoint in _hf_endpoints(root):
            url = f"{endpoint}/{RVC_HF_REPO}/resolve/main/{key}"
            try:
                _download_verified(url, target, size, sha256)
                break
            except (OSError, urllib.error.URLError, RuntimeError) as exc:
                errors.append(str(exc))
        else:
            raise RuntimeError(f"无法下载 RVC 训练底模 {key}，请检查网络或 HF_ENDPOINT。" + "；".join(errors[:2]))
    progress(10, f"RVC {sr} 训练底模已就绪")


def _install_rvc_assets(rvc: Path, root: Path) -> None:
    assets = rvc / "assets"
    for key, (size, sha256) in RVC_ASSETS.items():
        target = assets / RVC_ASSET_TARGETS[key]
        try:
            if (
                target.is_file() and not target.is_symlink() and target.stat().st_size == size
                and (not sha256 or _sha256(target) == sha256)
            ):
                continue
        except OSError:
            pass
        errors = []
        for endpoint in _hf_endpoints(root):
            url = f"{endpoint}/{RVC_HF_REPO}/resolve/main/{key}"
            try:
                print(f"[语音引擎] 下载 RVC 推理资源 {key} ({size / 1024**2:.1f} MiB)", flush=True)
                print(f"AUDIO_EST:{int(size)}", flush=True)
                _download_verified(url, target, size, sha256)
                break
            except (OSError, urllib.error.URLError, RuntimeError) as exc:
                errors.append(str(exc))
        else:
            raise RuntimeError(f"无法下载 RVC 资源 {key}，请检查网络或 HF_ENDPOINT。" + "；".join(errors[:2]))


def _ensure_ffmpeg() -> None:
    def available():
        return all(shutil.which(os.getenv("AUDIO_" + tool.upper()) or tool) for tool in ("ffmpeg", "ffprobe"))

    if available():
        return
    apt = shutil.which("apt-get")
    if not apt:
        raise RuntimeError("未找到 ffmpeg 或 ffprobe，请先安装 ffmpeg 后重试")
    progress(5, "正在安装音频处理工具 ffmpeg")
    _run([apt, "update", "-qq"], label="刷新 apt 软件源")
    _run([apt, "install", "-y", "-qq", "ffmpeg"], label="安装 ffmpeg")
    if not available():
        raise RuntimeError("ffmpeg 或 ffprobe 仍不可用，请检查软件源和自定义路径")


def _install_tts(root: Path, work: Path, *, force: bool) -> None:
    directory = tts_dir(work)
    directory.mkdir(parents=True, exist_ok=True)
    python = tts_python(work)
    (directory / ".ready").unlink(missing_ok=True)
    if force and (directory / ".venv").exists():
        shutil.rmtree(directory / ".venv")
    _create_venv(directory / ".venv", TTS_PYTHON)
    pip_index = _pip_index(root)
    torch_index = _torch_index(root)
    progress(10, "正在安装 VoxCPM2 的 PyTorch 运行环境（CUDA 12.8）", est_bytes=2800 * 1024**2)
    _pip_install(python, ["torch==2.8.0+cu128", "torchaudio==2.8.0+cu128"], pip_index, extra=torch_index)
    progress(16, "正在安装 VoxCPM2 语音克隆引擎", est_bytes=250 * 1024**2)
    _pip_install(python, [f"voxcpm=={VOXCPM_VERSION}", "torchcodec==0.6.0", "huggingface-hub>=0.23", "soundfile>=0.13"], pip_index)
    progress(22, "正在校验 VoxCPM2 运行环境")
    _verify_python(
        python,
        "import torch, torchaudio, soundfile, voxcpm, torchcodec; assert torch.__version__ == torchaudio.__version__ == '2.8.0+cu128'; print('tts', torch.__version__, torchaudio.__version__, voxcpm.__version__ if hasattr(voxcpm, '__version__') else '')",
        label="校验 VoxCPM2 与 PyTorch",
    )
    _write_marker(directory / ".ready", {
        "engine": "voxcpm", "version": VOXCPM_VERSION, "rvc_commit": RVC_COMMIT,
        "python": str(python), "created": time.time(),
    })


def _download_tts_model(root: Path, work: Path) -> None:
    directory = default_model_dir(work)

    def verified():
        if not model_dir_ready(directory):
            return False
        stamp = _model_stamp(directory)
        if not all(_sha256(directory / name) == digest for name, digest in VOXCPM_SHA256.items()):
            return False
        _write_marker(directory / ".verified.json", stamp)
        return True

    if os.getenv("VOXCPM_MODEL_DIR"):
        if not model_dir_ready(directory):
            raise RuntimeError("自定义 VOXCPM_MODEL_DIR 缺少必需文件，请核对目录或取消设置后重试")
        return
    if verified():
        print("[语音引擎] VoxCPM2 模型已存在，跳过下载", flush=True)
        return
    tts_python_path = tts_python(work)
    progress(26, "正在下载 VoxCPM2 模型（约 5 GB，可断点续传）", est_bytes=sum(VOXCPM_MODEL_FILES.values()))
    env = dict(os.environ, PYTHONUTF8="1", HF_HUB_DISABLE_TELEMETRY="1")
    endpoints = _hf_endpoints(root)
    code = (
        "import os\nfrom huggingface_hub import snapshot_download\n"
        f"snapshot_download(repo_id={VOXCPM_MODEL_ID!r}, revision={VOXCPM_REV!r}, "
        f"local_dir={str(directory)!r}, allow_patterns={list(VOXCPM_MODEL_FILES)!r}, "
        "force_download=bool(int(os.environ['AUDIO_REDOWNLOAD'])))\n"
    )
    refresh = model_dir_ready(directory)
    for endpoint in endpoints:
        try:
            _run([str(tts_python_path), "-c", code],
                 env=dict(env, HF_ENDPOINT=endpoint, AUDIO_REDOWNLOAD=str(int(refresh))),
                 label="下载 VoxCPM2 权重")
        except RuntimeError:
            continue
        if verified():
            return
        refresh = True
    raise RuntimeError("VoxCPM2 权重下载或校验失败，请重试安装。")


def _install_rvc(root: Path, work: Path, *, force: bool) -> None:
    directory = rvc_dir(work)
    directory.mkdir(parents=True, exist_ok=True)
    progress(30, "正在下载 RVC 音色转换推理代码")
    _git_checkout_rvc(directory, root)
    if force and (directory / ".venv").exists():
        shutil.rmtree(directory / ".venv")
    python = rvc_python(work)
    (directory / ".ready").unlink(missing_ok=True)
    _create_venv(directory / ".venv", RVC_PYTHON)
    pip_index = _pip_index(root)
    torch_index = _torch_index(root)
    progress(36, "正在安装 RVC 的 PyTorch 运行环境（CUDA 12.8）", est_bytes=2800 * 1024**2)
    _pip_install(python, ["torch==2.7.1+cu128", "torchaudio==2.7.1+cu128"], pip_index, extra=torch_index)
    progress(42, "正在安装 RVC 推理依赖", est_bytes=350 * 1024**2)
    _pip_install(python, RVC_PACKAGES, pip_index)
    progress(48, "正在下载 HuBERT 与 RMVPE 推理资源", est_bytes=sum(size for size, _ in RVC_ASSETS.values()))
    _install_rvc_assets(directory, root)
    progress(52, "正在校验 RVC 音色转换环境")
    _verify_python(
        python,
        "import torch, torchaudio, transformers, faiss, librosa, soundfile, av, ffmpeg, parselmouth, einops; assert torch.__version__ == torchaudio.__version__ == '2.7.1+cu128'; print('rvc', torch.__version__, transformers.__version__)",
        cwd=directory, label="校验 RVC 依赖",
    )
    _write_marker(directory / ".ready", {
        "engine": "rvc", "commit": RVC_COMMIT, "python": str(python), "created": time.time(),
    })


def _install_sovits(root: Path, work: Path, *, force: bool) -> None:
    directory = sovits_dir(work)
    directory.mkdir(parents=True, exist_ok=True)
    progress(56, "正在下载 GPT-SoVITS 推理代码（bilibili/GPT-SoVITS）")
    _git_checkout_sovits(directory, root)
    if force and (directory / ".venv").exists():
        shutil.rmtree(directory / ".venv")
    python = sovits_python(work)
    (directory / ".ready").unlink(missing_ok=True)
    _create_venv(directory / ".venv", SOVITS_PYTHON)
    pip_index = _pip_index(root)
    torch_index = _torch_index(root)
    progress(60, "正在安装 GPT-SoVITS 的 PyTorch 运行环境（CUDA 12.8）", est_bytes=2800 * 1024**2)
    _pip_install(
        python,
        ["torch==2.8.0+cu128", "torchaudio==2.8.0+cu128", "torchcodec==0.6.0"],
        pip_index, extra=torch_index,
    )
    progress(66, "正在安装 GPT-SoVITS 推理依赖（requirements.txt）", est_bytes=500 * 1024**2)
    requirements = directory / "requirements.txt"
    if not requirements.is_file():
        raise RuntimeError("GPT-SoVITS 代码目录缺少 requirements.txt，请重新安装")
    uv = _find_uv()
    if uv:
        cmd = [uv, "pip", "install", "--python", str(python), "--index-url", pip_index, "-r", str(requirements), "resampy"]
    else:
        cmd = [str(python), "-m", "pip", "install", "--index-url", pip_index, "-r", str(requirements), "resampy"]
    _run(cmd, label="安装 GPT-SoVITS Python 依赖")
    progress(72, "正在校验 GPT-SoVITS 推理环境")
    _verify_python(
        python,
        "import sys; sys.path.insert(0, 'GPT_SoVITS')\n"
        "import torch, torchaudio, soundfile, librosa, resampy, transformers, onnxruntime, pyopenjtalk, nltk, fast_langdetect\n"
        "from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config\n"
        "assert torch.__version__ == torchaudio.__version__\n"
        "print('sovits', torch.__version__, transformers.__version__)\n",
        cwd=directory, label="校验 GPT-SoVITS 推理环境",
    )
    _write_marker(directory / ".ready", {
        "engine": "sovits", "commit": SOVITS_COMMIT, "version": SOVITS_VERSION,
        "python": str(python), "created": time.time(),
    })


def install(
    root: Path, *, force: bool = False, skip_model: bool = False, skip_tts: bool = False,
    skip_rvc: bool = False, skip_sovits: bool = False, skip_qwen: bool = False,
) -> None:
    root = root.expanduser().resolve()
    work = studio_dir(root)
    if (
        work.is_symlink() or tts_dir(work).is_symlink() or rvc_dir(work).is_symlink()
        or sovits_dir(work).is_symlink() or qwen_dir(work).is_symlink()
    ):
        raise RuntimeError("语音引擎目录不能是链接")
    work.mkdir(parents=True, exist_ok=True)
    progress(2, "正在准备语音工坊运行目录")
    _ensure_ffmpeg()
    errors: list[str] = []
    if not skip_tts:
        try:
            _install_tts(root, work, force=force)
            if not skip_model:
                _download_tts_model(root, work)
        except Exception as exc:  # noqa: BLE001 - keep installing the other engines
            errors.append(f"VoxCPM2: {exc}")
    if not skip_rvc:
        try:
            _install_rvc(root, work, force=force)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"RVC: {exc}")
    if not skip_sovits:
        try:
            _install_sovits(root, work, force=force)
            if not skip_model:
                _install_sovits_assets(root, work)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"GPT-SoVITS: {exc}")
    if not skip_qwen:
        try:
            _install_qwen(root, work, force=force)
            if not skip_model:
                _download_qwen_model(root, work, QWEN_DEFAULT_MODEL)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Qwen3-TTS: {exc}")
    uv = _find_uv()
    if uv and not os.getenv("UV_INTERNAL__PARENT_INTERPRETER") and ".cache/uv/" not in sys.executable:
        try:
            subprocess.run(
                [uv, "cache", "prune"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
    if errors:
        raise RuntimeError("部分语音引擎安装未完成，其余引擎已保留，可稍后点击「安装 / 补全语音引擎」重试：" + "；".join(errors))
    progress(100, "语音引擎已就绪")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="安装 GPT-SoVITS 语音工坊独立运行环境（GPT-SoVITS + Qwen3-TTS + VoxCPM2 + RVC）")
    parser.add_argument("root", type=Path, help="工作台仓库根目录")
    parser.add_argument("--force", action="store_true", help="重建隔离 Python 环境")
    parser.add_argument("--model-only", action="store_true", help="用已安装的环境补全并校验 VoxCPM2 模型")
    parser.add_argument("--sovits-assets-only", action="store_true", help="只补全并校验 GPT-SoVITS 词法资源与 v2 权重")
    parser.add_argument("--qwen-model-only", choices=sorted(QWEN_MODELS), help="只补全并校验指定规格的 Qwen3-TTS 权重")
    parser.add_argument("--rvc-train-assets-only", action="store_true", help="只补全 RVC 音色训练所需的预训练底模与依赖")
    parser.add_argument("--rvc-sr", choices=sorted(RVC_TRAIN_PRETRAINED), default="40k", help="RVC 训练底模采样率")
    parser.add_argument("--skip-model", action="store_true", help="只安装运行环境，不下载各引擎权重")
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--skip-rvc", action="store_true")
    parser.add_argument("--skip-sovits", action="store_true")
    parser.add_argument("--skip-qwen", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.model_only:
            _download_tts_model(args.root, studio_dir(args.root))
        elif args.sovits_assets_only:
            root = args.root.expanduser().resolve()
            _install_sovits_assets(root, studio_dir(root))
        elif args.qwen_model_only:
            root = args.root.expanduser().resolve()
            _download_qwen_model(root, studio_dir(root), args.qwen_model_only)
        elif args.rvc_train_assets_only:
            root = args.root.expanduser().resolve()
            _install_rvc_train_assets(root, studio_dir(root), args.rvc_sr)
        else:
            install(
                args.root, force=args.force, skip_model=args.skip_model, skip_tts=args.skip_tts,
                skip_rvc=args.skip_rvc, skip_sovits=args.skip_sovits, skip_qwen=args.skip_qwen,
            )
        return 0
    except Exception as exc:  # noqa: BLE001 - surfaced through the job protocol
        print(f"AUDIO_ERROR:{exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
