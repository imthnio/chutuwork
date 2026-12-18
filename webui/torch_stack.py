"""Fetch pinned CUDA wheels separately so their dependencies can use the local PyPI mirror."""

import hashlib
import os
import platform
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# SHA-256 from the official https://download.pytorch.org/whl/cu128/ index.
WHEELS = {
    "2.8.0": {
        "torch-2.8.0": "039b9dcdd6bdbaa10a8a5cd6be22c4cb3e3589a341e5f904cbb571ca28f55bed",
        "torchvision-0.23.0": "93f1b5f56b20cd6869bca40943de4fd3ca9ccc56e1b57f47c671de1cdab39cdb",
        "torchaudio-2.8.0": "f4409df567d0723a7a3a89d32c7552a17e0ff6f137ea26a0d268c665259b2995",
    },
    "2.11.0": {
        "torch-2.11.0": "c9a7ca4c74fae10a58e6175b4b2cea953f9322bb6562bbf339ad6a05f52190ad",
        "torchvision-0.26.0": "8f2629d056570c929b0a1d5473d9cb0320b90bda1764bda353553a72cc6b2069",
        "torchaudio-2.11.0": "c30e28573bbfe82b2e8b2168b8877bf978225ae23789a12631306bac65033e3a",
    },
}


def valid(file, digest):
    if file.is_symlink() or not file.is_file():
        return False
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def fetch(cache, spec, digest):
    wheel = cache / f"{spec}+cu128-cp311-cp311-manylinux_2_28_x86_64.whl"
    if valid(wheel, digest):
        return wheel
    part = cache / (wheel.name + ".part")
    if part.is_symlink() or Path(str(part) + ".aria2").is_symlink():
        raise ValueError("临时文件不能是链接")
    url = "https://download-r2.pytorch.org/whl/cu128/" + wheel.name.replace("+", "%2B")
    print("[PyTorch] 分段下载 " + spec, flush=True)
    subprocess.run(
        [
            "aria2c",
            "--no-conf",
            "-c",
            "-x16",
            "-s16",
            "-k8M",
            "--file-allocation=none",
            "--auto-file-renaming=false",
            "--max-tries=3",
            "--connect-timeout=12",
            "--timeout=45",
            "--retry-wait=3",
            "--summary-interval=15",
            "--console-log-level=warn",
            "--dir=" + str(cache),
            "--out=" + part.name,
            url,
        ],
        check=True,
    )
    if not valid(part, digest):
        part.unlink(missing_ok=True)
        raise ValueError("PyTorch 文件校验失败")
    part.replace(wheel)
    return wheel


def install(release, index, audio):
    specs = {
        k: v
        for k, v in WHEELS[release].items()
        if audio or not k.startswith("torchaudio-")
    }
    try:
        if all(version(k.split("-")[0]) == k.split("-")[1] + "+cu128" for k in specs):
            return True
    except PackageNotFoundError:
        pass
    if not (
        sys.platform == "linux"
        and platform.machine() == "x86_64"
        and sys.version_info[:2] == (3, 11)
        and shutil.which("aria2c")
        and os.environ.get("KREA2_FAST_TORCH") != "0"
    ):
        return False
    import fcntl

    cache = Path.home() / ".cache/krea2-wheels"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        files = [str(fetch(cache, spec, digest)) for spec, digest in specs.items()]
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--default-index",
                index,
                *files,
            ],
            check=True,
        )
    return True


if __name__ == "__main__":
    try:
        if not install(sys.argv[1], sys.argv[2], "--no-audio" not in sys.argv):
            sys.exit(1)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"[PyTorch] 快速安装未完成，改用常规源。{error}", file=sys.stderr)
        sys.exit(1)
