"""Install the isolated runtimes for 语音工坊 (VoxCPM2 cloning TTS + RVC conversion).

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
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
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
]

TTS_PYTHON = "3.11"
RVC_PYTHON = "3.12"


def progress(percent: int, message: str) -> None:
    print(f"AUDIO:{max(0, min(100, int(percent)))}:{message}", flush=True)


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
            tmp.replace(dest)
            return
        except RuntimeError as exc:
            errors.append(str(exc))
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
    raise RuntimeError("无法获取 RVC 代码，请检查 GitHub 网络或设置 AUDIO_RVC_REPO_URL。" + "；".join(errors[:2]))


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
    progress(20, "正在安装 VoxCPM2 的 PyTorch 运行环境（CUDA 12.8）")
    _pip_install(python, ["torch==2.8.0+cu128", "torchaudio==2.8.0+cu128"], pip_index, extra=torch_index)
    progress(32, "正在安装 VoxCPM2 语音克隆引擎")
    _pip_install(python, [f"voxcpm=={VOXCPM_VERSION}", "torchcodec==0.6.0", "huggingface-hub>=0.23", "soundfile>=0.13"], pip_index)
    progress(45, "正在校验 VoxCPM2 运行环境")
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
    progress(52, "正在下载 VoxCPM2 模型（约 5 GB，可断点续传）")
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
    progress(66, "正在下载 RVC 音色转换推理代码")
    _git_checkout_rvc(directory, root)
    if force and (directory / ".venv").exists():
        shutil.rmtree(directory / ".venv")
    python = rvc_python(work)
    (directory / ".ready").unlink(missing_ok=True)
    _create_venv(directory / ".venv", RVC_PYTHON)
    pip_index = _pip_index(root)
    torch_index = _torch_index(root)
    progress(73, "正在安装 RVC 的 PyTorch 运行环境（CUDA 12.8）")
    _pip_install(python, ["torch==2.7.1+cu128", "torchaudio==2.7.1+cu128"], pip_index, extra=torch_index)
    progress(81, "正在安装 RVC 推理依赖")
    _pip_install(python, RVC_PACKAGES, pip_index)
    progress(88, "正在下载 HuBERT 与 RMVPE 推理资源")
    _install_rvc_assets(directory, root)
    progress(92, "正在校验 RVC 音色转换环境")
    _verify_python(
        python,
        "import torch, torchaudio, transformers, faiss, librosa, soundfile, av, ffmpeg, parselmouth, einops; assert torch.__version__ == torchaudio.__version__ == '2.7.1+cu128'; print('rvc', torch.__version__, transformers.__version__)",
        cwd=directory, label="校验 RVC 依赖",
    )
    _write_marker(directory / ".ready", {
        "engine": "rvc", "commit": RVC_COMMIT, "python": str(python), "created": time.time(),
    })


def install(root: Path, *, force: bool = False, skip_model: bool = False, skip_tts: bool = False, skip_rvc: bool = False) -> None:
    root = root.expanduser().resolve()
    work = studio_dir(root)
    if work.is_symlink() or tts_dir(work).is_symlink() or rvc_dir(work).is_symlink():
        raise RuntimeError("语音引擎目录不能是链接")
    work.mkdir(parents=True, exist_ok=True)
    progress(2, "正在准备语音工坊运行目录")
    _ensure_ffmpeg()
    if not skip_tts:
        _install_tts(root, work, force=force)
        if not skip_model:
            _download_tts_model(root, work)
    if not skip_rvc:
        _install_rvc(root, work, force=force)
    progress(100, "语音引擎已就绪")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="安装语音工坊独立运行环境（VoxCPM2 + RVC）")
    parser.add_argument("root", type=Path, help="工作台仓库根目录")
    parser.add_argument("--force", action="store_true", help="重建隔离 Python 环境")
    parser.add_argument("--model-only", action="store_true", help="用已安装的环境补全并校验 VoxCPM2 模型")
    parser.add_argument("--skip-model", action="store_true", help="只安装运行环境，不下载 VoxCPM2 权重")
    parser.add_argument("--skip-tts", action="store_true")
    parser.add_argument("--skip-rvc", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.model_only:
            _download_tts_model(args.root, studio_dir(args.root))
        else:
            install(args.root, force=args.force, skip_model=args.skip_model, skip_tts=args.skip_tts, skip_rvc=args.skip_rvc)
        return 0
    except Exception as exc:  # noqa: BLE001 - surfaced through the job protocol
        print(f"AUDIO_ERROR:{exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
