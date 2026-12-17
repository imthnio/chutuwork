"""Private per-image prompt records. Downloads contain only the original pixels."""

import hashlib
import json
import re
import tempfile
from pathlib import Path


def record_path(image: Path) -> Path:
    return image.with_name(f".{image.name}.prompt.json")


def fingerprint(image: Path) -> str:
    with image.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_prompt(image: Path, prompt: str, *, negative: str = "", caption: str = "") -> None:
    match = re.fullmatch(r"\d{8}-\d{6}-\d{3}_(-?\d+)\.png", image.name)
    record = {
        "prompt": prompt,
        "negative_prompt": negative,
        "reference_caption": caption,
        "seed": int(match[1]) if match else None,
        "sha256": fingerprint(image),
    }
    # Publish a complete record without clobbering an existing file or link.
    with tempfile.NamedTemporaryFile(dir=image.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(json.dumps(record, ensure_ascii=False).encode())
            out.flush()
            record_path(image).hardlink_to(tmp)
        finally:
            tmp.unlink(missing_ok=True)


def read_prompt(image: Path) -> dict | None:
    path = record_path(image)
    if path.is_symlink() or not path.is_file():
        return None
    try:
        record = json.loads(path.read_bytes())
        if not isinstance(record, dict) or not isinstance(record.get("prompt"), str):
            return None
        if record.get("sha256") != fingerprint(image):
            return None
        return {key: record.get(key) for key in ("prompt", "negative_prompt", "reference_caption", "seed")}
    except (ValueError, OSError, RecursionError):
        return None


def publish_image(image: Path, destination: Path, prompt: str, **extra) -> None:
    # The generator writes to a staging directory on the gallery filesystem.
    # Make the image visible only once its own prompt is ready.
    save_prompt(image, prompt, **extra)
    record_path(destination).hardlink_to(record_path(image))
    try:
        destination.hardlink_to(image)
    except OSError:
        record_path(destination).unlink(missing_ok=True)
        raise


def rename_image(src: Path, dst: Path) -> None:
    old, new = record_path(src), record_path(dst)
    if new.exists() or new.is_symlink() or old.is_symlink():
        raise FileExistsError("图片提示词记录冲突")
    if not old.is_file():
        src.rename(dst)
        return
    old.rename(new)
    try:
        src.rename(dst)
    except OSError:
        new.rename(old)
        raise


def remove_image(image: Path) -> None:
    image.unlink()
    record_path(image).unlink(missing_ok=True)
