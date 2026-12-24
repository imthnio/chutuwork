"""Opt-in installer for Anima-Gem. No work on import or Krea 2 startup."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __package__:
    from . import gem_snapref
    from .shared_models import find_files
else:
    import gem_snapref
    from shared_models import find_files

REV = "a277b5bf213e8a44fa34817b7770b54f86ef4cea"  # ComfyUI v0.46.0
AUTODL = Path("/.autodl-model/data")
FILES = (
    (
        "diffusion_models",
        "Anima-Gem-2.9B-v3.safetensors",
        5843204206,
        "0bae4ce9a7373d419e4cf76b8e5362fb3431004eca6c3abfc7f3aed6cb36aa0a",
    ),
    (
        "text_encoders",
        "qwen_3_06b_base.safetensors",
        1192135096,
        "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
    ),
    (
        "vae",
        "qwen_image_vae.safetensors",
        253806246,
        "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
    ),
)
# Runtime assets: the three model files above plus the SnapRef v3 reference
# adapter (stored under models/loras). FILES stays the workflow's model list.
ASSETS = (*FILES, gem_snapref.adapter_entry())


def progress(text):
    print("GEM:" + text, flush=True)


def stamp(p):
    stat = p.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def read_runtime(record):
    """The ComfyUI installation can outlive a specific Anima checkpoint."""
    try:
        if record.is_symlink():
            return None
        info = json.loads(record.read_text())
        if (
            info["version"] != REV
            or not Path(info["python"]).is_file()
            or not (Path(info["comfy"]) / "nodes.py").is_file()
        ):
            return None
        return info
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return None


def configured(root):
    info = read_runtime(root / "config/gem_runtime.json")
    if info is None:
        return None
    try:
        for kind, name, _, _ in ASSETS:
            cur = stamp(Path(info["models"]) / kind / name)
            saved = info["stamps"][name]
            # Ignore st_dev (index 0) because overlayfs/AutoFS device IDs change across container reboots.
            if cur[1:] != saved[1:]:
                return None
        return info
    except (OSError, ValueError, TypeError, KeyError):
        return None


def candidates(root):
    home = Path.home()
    managed = root / "extensions/gem-comfy"
    roots = [
        home / "ComfyUI",
        home / "autodl-tmp/ComfyUI",
        Path("/workspace/ComfyUI"),
        Path("/data/ComfyUI"),
        Path("/opt/ComfyUI"),
        managed,
    ]
    if os.getenv("GEM_COMFY"):
        roots.insert(0, Path(os.environ["GEM_COMFY"]))
    return [path for path in dict.fromkeys(roots) if (path / "nodes.py").is_file()]


def sources(root, kind, name):
    models = root / "sd-models"
    if os.getenv("GEM_MODEL_DIR"):
        folder = Path(os.environ["GEM_MODEL_DIR"]).expanduser()
        yield folder / name
        yield folder / kind / name
    for folder in (Path.home() / "autodl-fs", Path("/workspace"), Path("/data")):
        yield folder / "krea2-cache/anima" / name
    yield models / "anima" / name
    yield models / "krea2" / name
    for public in (AUTODL, Path("/.autodl")):
        yield public / "circlestone-labs/Anima/split_files" / kind / name
        if kind == "diffusion_models":
            yield public / "zamay/Anima-Gem-2.9B" / name
            yield public / "80/0d/18/800d188ad7a98e5ca8807a0ce8c03239"
    for path in candidates(root):
        yield path / "models" / kind / name
    for base in (
        "/public/models",
        "/.autodl-model/data/ComfyUI/models",
        "/workspace/models",
        "/data/models",
    ):
        yield Path(base) / kind / name
    yield from find_files([name])


def matching(path, size, digest):
    try:
        if path.is_file() and path.stat().st_size == size:
            with path.open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest() == digest
    except OSError:
        pass
    return False


def transfer(name, size, loaded, speed):
    loaded = min(size, max(0, loaded))
    percent = min(99.9, 100 * loaded / size)
    eta = round((size - loaded) / speed) if speed > 0 else None
    scale = 1024**2
    remaining = f"约 {eta // 60} 分 {eta % 60} 秒" if eta is not None else "估算中"
    message = f"{name} · {percent:.1f}% · {loaded / scale:.0f} / {size / scale:.0f} MiB · {speed / scale:.2f} MiB/s · 剩余{remaining}"
    print(
        "GEM_TRANSFER:" + json.dumps({"progress": percent, "message": message}),
        flush=True,
    )


def segmented(path, url, size, digest):
    # Sparse aria2 files must never be resumed as a contiguous curl download.
    part = path.with_suffix(".aria.part")
    control = Path(str(part) + ".aria2")
    if part.is_symlink() or control.is_symlink():
        raise RuntimeError("请检查分段下载临时文件")
    if part.exists() and not control.exists():
        if matching(part, size, digest):
            part.replace(path)
            return True
        part.unlink()
    cmd = [
        "aria2c",
        "--no-conf",
        "-c",
        "-x16",
        "-s16",
        "-k8M",
        "--file-allocation=none",
        "--auto-file-renaming=false",
        "--connect-timeout=12",
        "--timeout=35",
        "--max-tries=2",
        "--retry-wait=3",
        "--summary-interval=2",
        "--human-readable=false",
        "--console-log-level=warn",
        "--enable-color=false",
        "--dir=" + str(part.parent),
        "--out=" + part.name,
        url,
    ]
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            m = re.search(r"\s(\d+)B?/\d+B?\(\d+%\).*?DL:(\d+)", line)
            if m:
                transfer(path.name, size, int(m[1]), int(m[2]))
    if proc.returncode == 0:
        progress("正在校验 " + path.name)
        if matching(part, size, digest):
            part.replace(path)
            return True
        part.unlink(missing_ok=True)
        control.unlink(missing_ok=True)
    return False


def download(path, kind, name, size, digest):
    part = path.with_suffix(".part")
    if part.is_symlink():
        raise RuntimeError("请检查下载临时文件")
    if part.exists() and part.stat().st_size >= size:
        if matching(part, size, digest):
            part.replace(path)
            return
        part.unlink()
    partial = path.with_suffix(".aria.part")
    use_aria = shutil.which("aria2c") and not part.exists()
    active = partial if use_aria else part
    occupied = active.stat().st_blocks * 512 if active.is_file() else 0
    if shutil.disk_usage(path.parent).free + occupied < size:
        raise RuntimeError("数据盘空间不足，请释放空间后重试")
    route = gem_snapref.remote_route(kind, name)
    official = "https://huggingface.co"
    preferred = (
        official if Path("/.mornai").exists() else os.getenv("HF_ENDPOINT") or official
    )
    for host in dict.fromkeys([preferred, official, "https://hf-mirror.com"]):
        if not host.startswith("https://"):
            continue
        progress("下载 " + name)
        url = host.rstrip("/") + "/" + route
        if use_aria and not part.exists():
            if segmented(path, url, size, digest):
                return
            if partial.exists() and Path(str(partial) + ".aria2").exists():
                continue
        command = [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "--connect-timeout",
            "15",
            "--speed-limit",
            "32768",
            "--speed-time",
            "45",
            "--retry",
            "2",
            "-C",
            "-",
            "-o",
            str(part),
            url,
        ]
        last = part.stat().st_size if part.is_file() else 0
        started = time.monotonic()
        with subprocess.Popen(command) as proc:
            while True:
                try:
                    proc.wait(3)
                    break
                except subprocess.TimeoutExpired:
                    if part.exists():
                        now = time.monotonic()
                        loaded = part.stat().st_size
                        transfer(
                            name, size, loaded, max(0, loaded - last) / max(0.001, now - started)
                        )
                        started, last = now, loaded
        progress("正在校验 " + name)
        if matching(part, size, digest):
            part.replace(path)
            return
        if part.exists() and (part.stat().st_size >= size or proc.returncode == 33):
            part.unlink()
    raise RuntimeError("下载或校验失败，请检查网络后重试 " + name)


def prepare_asset(root, models, entry):
    kind, name, size, digest = entry
    target = models / kind / name
    target.parent.mkdir(parents=True, exist_ok=True)
    progress("校验 " + name)
    if matching(target, size, digest):
        return
    if target.is_symlink():
        target.unlink()  # only the managed link, never the public file
    if target.exists():
        raise RuntimeError("已有文件校验失败，请移走后再试 " + str(target))
    for path in sources(root, kind, name):
        if matching(path, size, digest):
            progress("复用已有模型 " + name)
            target.symlink_to(path.resolve())
            return
    download(target, *entry)


def probe(path, python):
    if not python.is_file() or not (path / "comfy_extras/nodes_train.py").exists():
        return False
    check = (
        "import torch,nodes,comfy.supported_models as sm; from comfy_extras.nodes_train import TrainLoraNode;"
        "from comfy_kitchen.backends.eager.rope import rms_rope_split_half; import inspect; assert hasattr(sm,'Anima') and torch.cuda.is_available(); "
        "assert 'bypass_mode' in inspect.signature(TrainLoraNode.execute).parameters"
    )
    try:
        return (
            subprocess.run(
                [str(python), "-c", check],
                cwd=path,
                check=False,
                timeout=100,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def engine(root, managed_only=False):
    progress("检查 ComfyUI 和 GPU")
    for path in ([] if managed_only else candidates(root)):
        choices = [
            path / ".venv/bin/python",
            path / "venv/bin/python",
            Path.home() / "miniconda3/bin/python",
            Path("/opt/conda/bin/python"),
            Path("/usr/local/bin/python3"),
            Path(sys.executable),
        ]
        if os.getenv("GEM_PYTHON"):
            choices.insert(0, Path(os.environ["GEM_PYTHON"]))
        for python in choices:
            if probe(path, python):
                return path, python
    path = root / "extensions/gem-comfy"
    path.parent.mkdir(parents=True, exist_ok=True)
    settings_file = root / "config/download-sources.local.json"
    settings = {}
    if settings_file.exists():
        try:
            loaded = json.loads(settings_file.read_text())
            if isinstance(loaded, dict):
                settings = loaded
        except (OSError, ValueError):
            progress("下载源配置无效，使用默认线路")
    if not path.exists():
        progress("安装独立 ComfyUI 内核")
        for prefix in dict.fromkeys(
            [
                settings.get("github_url_prefix", ""),
                "",
                "https://hk.gh-proxy.com/",
                "https://gh-proxy.com/",
            ]
        ):
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                src = Path(tmp) / "source"
                cmd = [
                    "git",
                    "-c",
                    "http.lowSpeedLimit=131072",
                    "-c",
                    "http.lowSpeedTime=20",
                    "clone",
                    "--depth=1",
                    "--no-tags",
                    "--branch",
                    "v0.46.0",
                    prefix + "https://github.com/Comfy-Org/ComfyUI.git",
                    str(src),
                ]
                if (
                    subprocess.run(cmd, check=False).returncode == 0
                    and subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=src, text=True
                    ).strip()
                    == REV
                ):
                    src.rename(path)
                    break
    if (
        not (path / ".git").is_dir()
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True
        ).strip()
        != REV
    ):
        raise RuntimeError("未能获取指定版本的 ComfyUI，请检查 GitHub 连接")
    progress("为 ComfyUI 安装独立依赖，首次需要几分钟")
    python = path / ".venv/bin/python"
    if not python.exists():
        subprocess.run(
            ["uv", "venv", "--python", sys.executable, str(path / ".venv")], check=True
        )
    pip = ["uv", "pip", "install", "--python", str(python)]
    index = ["--index-url", settings.get("pip_index_url") or "https://pypi.org/simple"]
    pins = ["torch==2.8.0+cu128", "torchvision==0.23.0+cu128"]
    fast = Path(__file__).with_name("torch_stack.py")
    if subprocess.run(
        [str(python), str(fast), "2.8.0", index[-1], "--no-audio"], check=False
    ).returncode:
        subprocess.run(
            [
                *pip,
                *pins,
                *index,
                "--extra-index-url",
                "https://download.pytorch.org/whl/cu128",
                "--index-strategy",
                "unsafe-best-match",
            ],
            check=True,
        )
    # Headless worker does not need the frontend, media templates or docs.
    requirements = [
        line.strip()
        for line in (path / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith(("#", "comfyui-"))
    ]
    # uv gives extra indexes priority. Try the measured mirror on its own first.
    result = subprocess.run(
        [*pip, "--default-index", index[-1], *requirements], check=False
    )
    if result.returncode:
        if index[-1].rstrip("/") == "https://pypi.org/simple":
            raise RuntimeError("安装独立内核依赖失败，请检查网络")
        subprocess.run(
            [
                *pip,
                "--default-index",
                "https://pypi.org/simple",
                "--index",
                index[-1],
                *requirements,
            ],
            check=True,
        )
    if not probe(path, python):
        raise RuntimeError("ComfyUI 或 GPU 检测未通过，请检查驱动及安装日志")
    return path, python


def setup(root):
    if (
        Path("/.mornai").exists()
        and os.getenv("KREA2_MORNAI_PROXY") != "0"
        and not any(
            os.getenv(k)
            for k in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
        )
    ):
        proxy = "http://proxy.mornai.cn:7890"
        if (
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--proxy",
                    proxy,
                    "--max-time",
                    "8",
                    "-o",
                    os.devnull,
                    "https://huggingface.co/api/models/zamay/Anima-Gem-2.9B",
                ],
                check=False,
            ).returncode
            == 0
        ):
            os.environ["HTTPS_PROXY"] = proxy
            os.environ["NO_PROXY"] = (
                os.getenv("NO_PROXY", os.getenv("no_proxy", ""))
                + ",localhost,127.0.0.1,.cn,mirrors.aliyun.com,hf-mirror.com,gh-proxy.com"
            )
    os.environ.setdefault("UV_HTTP_TIMEOUT", "180")
    comfy, python = engine(root)
    models = (root / "sd-models/anima-gem").resolve()
    for entry in ASSETS:
        prepare_asset(root, models, entry)
    info = {
        "version": REV,
        "python": str(python),
        "comfy": str(comfy),
        "models": str(models),
        "stamps": {name: stamp(models / kind / name) for kind, name, _, _ in ASSETS},
    }
    file = root / "config/gem_runtime.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=file.parent, delete=False) as t:
        json.dump(info, t)
    os.replace(t.name, file)


if __name__ == "__main__":
    try:
        setup(Path(sys.argv[1]).resolve())
    except RuntimeError as err:
        print("FAIL:" + str(err), flush=True)
        sys.exit(1)
