"""Read-only, bounded model discovery on local and mounted cloud storage."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

if __package__:
    from .check_files import complete
    from .transfers import MODELS
else:
    from check_files import complete
    from transfers import MODELS

AUTODL = Path("/.autodl-model/data")
RAW = "krea2_raw_bf16.safetensors"
TURBO = "krea2_turbo_bf16.safetensors"
TEXT = "qwen3_vl_4b.safetensors"
VAE = "qwen_image_vae.safetensors"
TOKEN = "qwen3-vl-tokenizer/"
SIZES = {
    RAW: (26283332608,),
    TURBO: (26283332608,),
    "krea2_raw_fp8_scaled.safetensors": (13141730784,),
    "krea2_turbo_fp8_scaled.safetensors": (13141730784,),
    TEXT: (8875715136, 8875719384),
    VAE: (507591892, 253806246),
}
# Raw and Turbo have the same size, tensor names and shapes. Compare a sample
# of the first tensor as well as the complete safetensors offset table.
FIRST_TENSOR = {
    RAW: "4f8ccd4f13c33a28b6ce5cd5986a04824a6a5c0714d080f3ce2a27d317a38cef",
    TURBO: "50fa5d678cca8f8c4de26c01679c90148b14d0fbdc1ef7b6d086ba79c2ab3337",
    "krea2_raw_fp8_scaled.safetensors": "932d0d0f97093d06faa29c6e4a4e848714ff0876a3881e38dae24d0970785595",
    "krea2_turbo_fp8_scaled.safetensors": "9a5ee7418c4f707bec36cca9febcc8a64a607e8a0facb4e7c17ab5d9a9ab6c01",
}

# Comfy-Org/Krea-2 LFS SHA-256 at 588feaf955b08b9ac4723eeb751752ab045dba71.
# Hash freshly downloaded parts once, never during status polling.
DOWNLOAD_SHA256 = {
    RAW: "f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7",
    TURBO: "78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3",
    "krea2_raw_fp8_scaled.safetensors": "48cd5d6c100297968349b41a8e77c6591d1dac18a215807f5f25f59e5c54cd61",
    "krea2_turbo_fp8_scaled.safetensors": "eb4dd8c612cfd10f64f25b057e6e6bbcb5737c94a7372177e456dbf7579502f1",
    TEXT: "36f3ff447ef59201722e8f9ce6020c9819fdcfba6aa2608c4e09b1c0ce114e34",
    VAE: "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
}
SMALL = {
    TOKEN + "tokenizer.json": {
        "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
        "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7",
    },
    TOKEN + "tokenizer_config.json": {
        "c871ed314285a377eccf509b906aa5fe015d5e79a3ddab2c198467329127ead6",
        "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399",
    },
    TOKEN + "chat_template.jinja": {
        "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4"
    },
}
NAMES = {Path(key).name: key for key in (*SIZES, *SMALL)}
NAMES.update(
    {
        "raw.safetensors": RAW,
        "turbo.safetensors": TURBO,
        "qwen3vl_4b_bf16.safetensors": TEXT,
        "model.safetensors": TEXT,
        "diffusion_pytorch_model.safetensors": VAE,
    }
)
PUBLIC = re.compile(r"public|shared?|commons?|models?|公[共享]?盘|共享|模型", re.IGNORECASE)


def mount_roots(lines):
    for line in lines:
        fields = line.split()
        if len(fields) < 6:
            continue
        path = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4]))
        if (
            not path.is_absolute()
            or len(path.parts) < 2
            or path.parts[1]
            in {
                "proc",
                "dev",
                "init",
                "sys",
                "etc",
                "usr",
                "var",
                "run",
                "boot",
                "lib",
                "lib64",
                "bin",
                "sbin",
                "tmp",
            }
        ):
            continue
        if PUBLIC.search(str(path)) or "ro" in fields[5].split(","):
            yield path
        else:
            for folder in (
                "models",
                "public",
                "shared",
                "ComfyUI/models",
                "sd-models",
                "krea2-cache",
            ):
                yield path / folder


@lru_cache(maxsize=1)
def public_roots():
    paths = [
        AUTODL,
        Path("/.autodl"),
        Path("/public"),
        Path("/shared"),
        Path("/share"),
        Path("/models"),
    ]
    for parent in (
        Path("/mnt"),
        Path("/data"),
        Path("/workspace"),
        Path("/opt"),
        Path.home(),
    ):
        try:
            paths.extend(
                p
                for p in parent.iterdir()
                if PUBLIC.search(p.name) and not p.name.startswith(".")
            )
        except OSError:
            pass
    try:
        paths.extend(mount_roots(Path("/proc/self/mountinfo").read_text().splitlines()))
    except OSError:
        pass
    return tuple(dict.fromkeys(paths))


def roots():
    for item in os.getenv("KREA2_MODEL_ROOTS", "").split(os.pathsep):
        if item and Path(item).expanduser().is_absolute():
            yield Path(item).expanduser()
    yield from public_roots()
    for parent in (
        Path.home(),
        Path.home() / "autodl-tmp",
        Path("/workspace"),
        Path("/data"),
        Path("/opt"),
    ):
        for folder in ("ComfyUI/models", "sd-models", "krea2-cache"):
            yield parent / folder
    yield Path(os.getenv("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "hub"


def find_files(names, search=None):
    """Check exact names in root priority order, never follow directory symlinks recursively or scan /."""
    names = {n.casefold() for n in names}
    visited = set()
    end = time.monotonic() + 12
    remaining = 24000
    for root in (roots() if search is None else search):
        if not root.is_absolute() or root == Path("/"):
            continue
        queue = deque([(root, 0)])
        while queue and len(visited) < 700 and remaining > 0 and time.monotonic() < end:
            folder, level = queue.popleft()
            try:
                stat = folder.stat()
                key = stat.st_dev, stat.st_ino
                if key in visited or folder.resolve() == Path("/"):
                    continue
                visited.add(key)
                with os.scandir(folder) as entries:
                    for entry in entries:
                        remaining -= 1
                        if remaining < 0 or time.monotonic() >= end:
                            return
                        name = entry.name.casefold()
                        if name in names and entry.is_file():
                            yield Path(entry.path)
                        elif (
                            level < 6
                            and not name.startswith(".")
                            and entry.is_dir(follow_symlinks=False)
                        ):
                            if re.fullmatch("[0-9a-f]{2}", name) or name in {
                                "blobs",
                                "refs",
                                "node_modules",
                                "venv",
                                "output",
                                "datasets",
                                "logs",
                            }:
                                continue
                            sub = (Path(entry.path), level + 1)
                            if re.search(
                                r"krea|anima|qwen3-vl-4b|diffusion_models|text_encoder|tokenizer|vae|split_files",
                                name,
                            ):
                                queue.appendleft(sub)
                            elif not name.startswith("models--") and len(queue) < 1400:
                                queue.append(sub)
            except (OSError, RuntimeError):
                continue


def matches(path, key):
    try:
        size = path.stat().st_size
        if key in SMALL:
            return (
                size <= 16 * 1024**2
                and hashlib.sha256(path.read_bytes()).hexdigest() in SMALL[key]
            )
        if size not in SIZES[key] or not complete(path):
            return False
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(length))
            if key in FIRST_TENSOR:
                return hashlib.sha256(f.read(65536)).hexdigest() == FIRST_TENSOR[key]
            if key == TEXT:
                return any(
                    k.endswith("embed_tokens.weight")
                    and v.get("shape") == [151936, 2560]
                    for k, v in header.items()
                )
            if key == VAE:
                return any(
                    k.endswith(("decoder.conv1.weight", "decoder.conv_in.weight"))
                    and v.get("shape") == [384, 16, 3, 3, 3]
                    for k, v in header.items()
                )
            return False
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def link_krea(target, search=None):
    target.mkdir(exist_ok=True, parents=True)
    missing = {k for k in NAMES.values() if not (target / k).exists()}
    linked = 0
    if missing:
        for path in find_files([n for n, k in NAMES.items() if k in missing], search):
            key = NAMES[path.name.casefold()]
            if key not in missing or not matches(path, key):
                continue
            dest = target / key
            try:
                if dest.parent.is_symlink() or dest.exists() or dest.is_symlink():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.symlink_to(path.resolve(strict=True))
                print(f"[复用] {key} ← {path}", flush=True)
                missing.remove(key)
                linked += 1
                if not missing:
                    break
            except (OSError, RuntimeError):
                continue
    print(f"[模型] 本次新增 {linked} 个模型文件链接，原有文件保留。")
    return linked


def space_available(part: Path, name: str) -> bool:
    expected = next(size for _, file, size in MODELS if file == name)
    # Parallel aria2 files may be sparse. Only allocated blocks are reusable.
    allocated = part.stat().st_blocks * 512 if part.is_file() else 0
    return shutil.disk_usage(part.parent).free + allocated >= expected


def verified_download(part: Path, name: str) -> bool:
    key = NAMES.get(name)
    if not key or part.is_symlink() or not complete(part, name=name):
        return False
    if key in SMALL:
        return matches(part, key)
    if key not in DOWNLOAD_SHA256 or part.stat().st_size not in SIZES[key]:
        return False
    with part.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == DOWNLOAD_SHA256[key]


if __name__ == "__main__":
    if len(sys.argv) == 2:
        link_krea(Path(sys.argv[1]).resolve())
    else:
        check = {"--space": space_available, "--verify": verified_download}[sys.argv[1]]
        sys.exit(0 if check(Path(sys.argv[2]), sys.argv[3]) else 1)
