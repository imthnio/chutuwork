"""Model-specific uninstall plans. Only server-selected paths can be removed."""
import hashlib
import hmac
import secrets
import stat
from pathlib import Path
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

if __package__:
    from . import gem_backend, gem_setup, h3_backend, h3_training, shared_models
else:
    import gem_backend
    import gem_setup
    import h3_backend
    import h3_training
    import shared_models

KEY = secrets.token_bytes(32)
Model = Literal["krea", "gem", "h3"]
NAMES: dict[Model, str] = {"krea": "Krea 2", "gem": "Anima-Gem", "h3": "MINIMAX-H3"}


class Options(BaseModel):
    model: Model
    personal: bool = False
    runtime: bool = False


class Confirm(Options):
    token: str
    confirm: str


def plan(state, options):
    root, model = state.repo_root, options.model
    store = root / "sd-models"
    # The installer links this one directory to the instance's data disk.
    if store.is_symlink():
        store = store.resolve()
        allowed = {Path.home() / "autodl-tmp/sd-models", Path("/workspace/sd-models"),
                   Path("/data/sd-models"), root.parent / "sd-models"}
        if store not in allowed:
            raise HTTPException(409, "模型目录指向自定义存储，已保护，请手动核对")
    digest = hmac.new(KEY, repr((model, options.personal, options.runtime)).encode(), hashlib.sha256)
    files, dirs, groups, notes = [], [], {}, ["公盘文件、外部模型库和系统缓存会保留。"]
    config = root / "config"

    def guard(folder, base):
        for part in folder.relative_to(base).parts:
            base = base / part
            if base.is_symlink() or base.is_mount():
                raise HTTPException(409, f"发现链接目录或挂载点 {base.name}，已停止卸载")

    def record(path, label):
        st = path.lstat()
        if not (stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode)):
            raise HTTPException(409, f"发现非常规文件 {path.name}，已停止卸载")
        digest.update(repr((str(path), st.st_dev, st.st_ino, st.st_size, st.st_ctime_ns)).encode())
        files.append(path)
        group = groups.setdefault(label, {"count": 0, "bytes": 0, "links": 0})
        group["count"] += 1
        if stat.S_ISLNK(st.st_mode):
            group["links"] += 1
        elif st.st_nlink == 1:
            group["bytes"] += st.st_blocks * 512

    def add(path, label, base=root):
        guard(path.parent, base)
        if path.is_symlink() or path.is_file():
            record(path, label)

    def weights(path):
        # Both installers can link directly to the other model's local VAE.
        # Removing the consumer's symlink is safe. Keep a file it still uses.
        suffixes = ("", ".part", ".aria2", ".part.aria2")
        if path.name == shared_models.VAE and not path.is_symlink():
            other = store / ("krea2" if model == "gem" else "anima-gem/vae") / path.name
            try:
                referenced = other.is_symlink() and path.is_file() and other.resolve() == path.resolve()
            except (OSError, RuntimeError) as exc:
                raise HTTPException(409, "无法确认共享 VAE 的引用，请检查模型链接") from exc
            if referenced:
                notes.append("另一模型仍在引用此 VAE，保留共享权重。")
                suffixes = suffixes[1:]
        for suffix in suffixes:
            add(Path(str(path) + suffix), "模型权重、分词器与下载残片", store)

    def selected(folder, label, match):
        guard(folder, root)
        if folder.is_dir():
            for path in sorted(folder.iterdir()):
                if match(path.name) and (path.is_file() or path.is_symlink()):
                    record(path, label)

    def tree(folder, label, remove=False):
        guard(folder, root)
        if not folder.is_dir():
            return
        for path in sorted(folder.iterdir()):
            if path.is_symlink() or not path.is_dir():
                record(path, label)
            else:
                tree(path, label, True)
        if remove:
            dirs.append(folder)

    guard(config, root)
    comfy = root / "extensions/gem-comfy"
    runtime = comfy / ".venv"
    shared = False
    if model == "gem":
        for kind, name, *_ in gem_setup.ASSETS:
            path = store / "anima-gem" / kind / name
            weights(path)
            for ext in (".part", ".aria.part", ".aria.part.aria2"):
                add(path.with_suffix(ext), "下载残片", store)
            # Anima Preview can also use the encoder and VAE. Never remove
            # private copies outside the Gem tree except the exact Gem model.
            other = store / "anima" / name
            if kind == "diffusion_models":
                weights(other)
            elif other.is_symlink():
                notes.append("保留 Anima 通用编码器和 VAE 链接。")
        add(config / "gem_runtime.json", "安装记录")
        selected(config / "gem-inputs", "临时参考图", gem_backend.INPUT.fullmatch)
        shared = (config / "h3.enabled").is_file()
        notes.append("可在 Anima-Gem 页面重新安装。")
        if options.personal:
            selected(root / "output_anima_loras", "Anima LoRA", gem_backend.LORA.fullmatch)
            selected(comfy / "output/Anima-Gem", "Anima 成品图", gem_backend.VALID.fullmatch)
    elif model == "h3":
        add(config / "h3.enabled", "启用记录")
        selected(config / "h3-refs", "临时参考视频", h3_backend.REF_VIDEO.fullmatch)
        tree(h3_training.source(root), "H3 训练脚本及缓存", True)
        add(store / "minimax-h3/taeh3.safetensors", "实时预览解码器", store)
        for name, _ in h3_backend.FILES.values():
            weights(store / "minimax-h3" / name)
        shared = (config / "gem_runtime.json").exists()
        notes.append("停用 H3。公盘权重可在视频页重新启用。")
        if options.personal:
            selected(root / "output_h3", "H3 视频", h3_backend.VIDEO.fullmatch)
            selected(root / "output_h3_loras", "H3 LoRA", gem_backend.LORA.fullmatch)
    else:
        runtime = root / "extensions/musubi_tuner/.venv"
        if (config / "h3.enabled").exists():
            shared = True
            notes.append("H3 训练共用 Musubi 的 Python 环境，予以保留。")
        for name in shared_models.SIZES:
            weights(store / "krea2" / name)
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            weights(store / "krea2/qwen3-vl-tokenizer" / name)
        notes.append("可从运行环境重新下载模型。若同时移除 Musubi 环境，需重新运行 install.sh。")
        if options.personal:
            for folder in (state.output_dir, state.custom_loras_dir):
                selected(folder, "Krea 训练与上传的 LoRA", gem_backend.LORA.fullmatch)
            # Training previews and resumable state live beside the LoRA files
            # in the shared output directory; they are personal data too.
            tree(state.output_dir / "sample", "Krea 训练预览图", True)
            for state_dir in sorted(state.output_dir.glob("*-state")):
                if state_dir.is_symlink() or not state_dir.is_dir():
                    add(state_dir, "Krea 续训状态")
                else:
                    tree(state_dir, "Krea 续训状态", True)
            tree(state.datasets_root, "Krea 全部训练项目、原图与缓存")
            tree(state.gen_output_dir, "Krea 生成图片与提示词")
            for path in (state.history_file, state.saved_configs_file):
                add(path, "训练历史与方案")

    if shared and model != "krea":
        notes.append("Anima-Gem 和 H3 共用 ComfyUI，保留运行环境。")
    can_remove = not shared and (runtime / "pyvenv.cfg").is_file()
    if options.runtime:
        if not can_remove:
            raise HTTPException(409, "运行环境仍需使用或已移除，请重新预览")
        tree(runtime, "独立 Python 运行环境", True)
    digest.update(repr([str(p) for p in dirs]).encode())
    return files, dirs, {"groups": groups, "notes": list(dict.fromkeys(notes)), "runtime": can_remove,
                         "name": NAMES[model], "token": digest.hexdigest()}


def install(app, state):
    def idle():
        if (state.busy() or state.uploads or state.parts.active()
                or state.download_status["state"] == "running"):
            raise HTTPException(409, "请先结束训练、生成、下载或上传任务")

    @app.get("/api/uninstall/models")
    def models():
        rows = []
        with state.files_lock:
            for model, name in NAMES.items():
                try:
                    groups = plan(state, Options(model=model))[2]["groups"]
                    present = bool(groups)
                    if model == "h3":
                        ready = (state.config_dir / "h3.enabled").is_file()
                    elif model == "gem":
                        ready = bool(gem_setup.configured(state.repo_root))
                    else:
                        ready = state.check_models()["ready"]
                    status = "已启用" if ready else ("有本地文件" if present else "未安装")
                    rows.append({"model": model, "name": name, "status": status, "present": present,
                                 "bytes": sum(g["bytes"] for g in groups.values())})
                except HTTPException as exc:
                    rows.append({"model": model, "name": name, "error": exc.detail})
        return rows

    @app.post("/api/uninstall/preview")
    def preview(options: Options):
        with state.files_lock, state.lock:
            idle()
            return JSONResponse(plan(state, options)[2], headers={"Cache-Control": "no-store"})

    @app.post("/api/uninstall/confirm")
    def uninstall(options: Confirm):
        with state.files_lock, state.lock:
            idle()
            if options.confirm != "卸载" + NAMES[options.model]:
                raise HTTPException(400, "模型名称不符")
            files, dirs, report = plan(state, options)
            if not secrets.compare_digest(options.token.encode(), report["token"].encode()):
                raise HTTPException(409, "文件或选项已变化，请重新查看清单")
            if options.model == "h3":
                state.h3_status = {"state": "idle", "message": "已停用"}
            elif options.model == "gem":
                # Migrate legacy empty markers before removing gem_runtime.json.
                marker = state.config_dir / "h3.enabled"
                if marker.is_file() and not marker.is_symlink() and not marker.stat().st_size:
                    runtime = h3_backend.engine(state.repo_root)
                    if runtime:
                        h3_backend.remember_engine(state.repo_root, runtime)
                state.gem_status = {"state": "idle", "message": "已卸载"}
            else:
                state.train_status = dict(state.initial_train, logs=[])
                state.gen_status = dict(state.initial_gen, logs=[])
            for path in files:
                path.unlink()
            for path in dirs:
                path.rmdir()
            state.parts.clear()
            return {"removed": len(files), "name": report["name"]}
