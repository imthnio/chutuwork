"""模型下载器和 WebUI 共用的轻量文件完整性检查。"""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=96)
def _complete(path: Path, name: str, size: int, mtime_ns: int, inode: int) -> bool:
    # 缓存键包含文件版本。轮询时不反复解析分词器或读取大型权重。
    if name.lower().endswith(".safetensors"):
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 2 <= length <= min(size - 8, 32 * 1024 * 1024):
                return False
            header = json.loads(stream.read(length))
        if not isinstance(header, dict):
            return False
        offsets = sorted(t["data_offsets"] for k, t in header.items() if k != "__metadata__")
        end = 0
        for start, stop in offsets:
            if type(start) is not int or start != end or type(stop) is not int or stop < start:
                return False
            end = stop
        return end > 0 and end + length + 8 == size
    if name.endswith(".json"):
        if size > 64 * 1024 * 1024:
            return False
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict) or not data:
            return False
        if name == "tokenizer.json":
            return isinstance(data.get("model"), dict) and bool(data["model"].get("vocab"))
        return name != "tokenizer_config.json" or bool(data.get("tokenizer_class"))
    with path.open("rb") as stream:
        return not stream.read(256).lstrip().lower().startswith((b"<!doctype", b"<html"))


def complete(path: Path, minimum: int = 1, name: str | None = None) -> bool:
    try:
        stat = path.stat()
        if stat.st_size < minimum or not path.is_file() or Path(f"{path}.aria2").exists():
            return False
        return _complete(path, name or path.name, stat.st_size, stat.st_mtime_ns, stat.st_ino)
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError):
        return False


if __name__ == "__main__":
    sys.exit(0 if complete(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]) else 1)
