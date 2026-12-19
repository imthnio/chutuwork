"""Small acknowledged file transfers for Studio behind buffering HTTP proxies."""
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

PART = 2 * 1024**2
TTL = 30 * 60


class Manifest(BaseModel):
    token: str = Field(min_length=32, max_length=32)
    kind: Literal["image", "lora", "gem_lora", "h3_lora"]
    name: str
    size: int = Field(gt=0)
    project: str = "my_krea2_lora"
    trigger: str = ""
    caption_from_filename: bool = False


@dataclass
class Upload:
    spec: Manifest
    path: Path
    touched: float
    received: int = 0
    receipt: dict | None = None

    def append(self, offset: int, data: bytes):
        end = offset + len(data)
        if not 0 < len(data) <= PART or offset < 0 or end > self.spec.size:
            raise HTTPException(400, "分块大小或位置不正确")
        if offset < self.received and end <= self.received:
            # An ACK can get lost after the write. Never append a replay twice.
            with self.path.open("rb") as f:
                f.seek(offset)
                if f.read(len(data)) == data:
                    return
            raise HTTPException(409, "重复分块与已保存内容不一致")
        if offset != self.received:
            raise HTTPException(409, "分块顺序不正确")
        with self.path.open("r+b" if offset else "xb") as f:
            f.seek(offset)
            f.write(data)
        self.received = end


class Uploads:
    """Single Studio process. All access is serialized by the app's files_lock."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.items: dict[str, Upload] = {}

    def begin(self, spec):
        if not re.fullmatch("[a-f0-9]{32}", spec.token):
            raise HTTPException(400, "上传编号无效")
        if spec.token in self.items:
            item = self.get(spec.token)
            if item.spec != spec:
                raise HTTPException(409, "上传信息已变更")
            return item
        if sum(item.receipt is None for item in self.items.values()) >= 16:
            raise HTTPException(429, "正在上传的文件太多，请稍后再试")
        path = self.folder / f".krea-{spec.token}.part"
        if path.exists() or path.is_symlink():
            raise HTTPException(409, "上传编号已使用，请重新选择文件")
        item = self.items[spec.token] = Upload(spec, path, time.monotonic())
        return item

    def get(self, token):
        item = self.items.get(token)
        if item is None:
            raise HTTPException(410, "上传已过期，请重新选择文件")
        item.touched = time.monotonic()
        return item

    def discard(self, token):
        item = self.items.pop(token, None)
        if item and item.receipt is None:
            item.path.unlink(missing_ok=True)

    def clear(self):
        """Remove every tracked upload and its temporary part file."""
        for token in list(self.items):
            self.discard(token)

    def expire(self):
        for token, item in list(self.items.items()):
            if time.monotonic() - item.touched > TTL:
                self.discard(token)

    def active(self):
        self.expire()
        return any(item.receipt is None for item in self.items.values())


def downloadable(path: Path, start: int | None, version: str):
    """Plain links still download the whole file. Pin each requested part to one revision."""
    if start is None:
        return FileResponse(path, filename=path.name, media_type="application/octet-stream")
    with path.open("rb") as f:
        stat = os.fstat(f.fileno())
        tag = f"{stat.st_ino:x}-{stat.st_mtime_ns:x}-{stat.st_size:x}"
        if (start or version) and version != tag:
            raise HTTPException(409, "下载中的文件已变更，请重新下载")
        if not 0 <= start < stat.st_size:
            raise HTTPException(416, "下载位置无效")
        f.seek(start)
        data = f.read(min(4 * PART, stat.st_size - start))
    return Response(data, media_type="application/octet-stream", headers={
        "Cache-Control": "no-store", "X-File-Version": tag, "X-File-Size": str(stat.st_size),
        "X-File-Offset": str(start),
    })
