"""Enumerate only Studio data, never descend through links or into model storage."""
import hashlib
import hmac
import secrets
from pathlib import Path

from fastapi import HTTPException

_KEY = secrets.token_bytes(32)
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def inventory(state):
    files, folders, totals = [], [], {}
    signature = hmac.new(_KEY, digestmod=hashlib.sha256)

    def verify(path):
        if path.is_symlink() or path.is_mount():
            raise HTTPException(409, f"发现链接或单独挂载的目录 {path.name}，请核实后再清理")

    def record(path, label):
        stat = path.lstat()
        signature.update(repr((str(path), stat.st_ino, stat.st_mtime_ns, stat.st_size)).encode())
        files.append(path)
        item = totals.setdefault(label, {"count": 0, "bytes": 0})
        item["count"] += 1
        item["bytes"] += stat.st_size

    def scan(path: Path, label, all_files=False):
        verify(path)
        for f in sorted(path.iterdir()):
            if f.is_symlink():
                raise HTTPException(409, f"数据中包含链接 {f.name}，请核实后再清理")
            if f.is_dir():
                scan(f, label, all_files or f.name.endswith("-state"))
                if all_files or f.name.endswith("-state"):
                    folders.append(f)
            elif f.is_file() and (all_files or f.suffix.lower() in IMAGES | {".safetensors", ".ckpt", ".pt", ".tmp"}):
                record(f, label)

    verify(state.datasets_root.parent)
    scan(state.datasets_root, "全部训练项目（原图、描述、特征缓存和配置）", True)
    scan(state.output_dir, "训练成品、中间权重、续训状态和预览图")
    scan(state.custom_loras_dir, "上传的 LoRA", True)
    scan(state.gen_output_dir, "生成图片及附属文件", True)
    verify(state.config_dir)
    for f in (state.history_file, state.saved_configs_file):
        verify(f)
        if f.is_file():
            record(f, "训练历史与保存的方案")
    return files, folders, {"groups": totals, "token": signature.hexdigest(), "count": len(files)}


def clear_private(state, token):
    files, folders, report = inventory(state)
    if not token.isascii() or not secrets.compare_digest(report["token"], token):
        raise HTTPException(409, "数据有变化，请重新查看清单后确认")
    for path in files:
        path.unlink()
    for path in folders:
        path.rmdir()
    state.train_status = dict(state.initial_train, logs=[])
    state.gen_status = dict(state.initial_gen, logs=[])
    return {"deleted": len(files)}
