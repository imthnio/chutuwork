"""Run in the selected ComfyUI interpreter, never inside the web server."""

import json
import logging
import math
import os
import secrets
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent

if __package__:
    from .gem_snapref import ADAPTER as SNAPREF_ADAPTER
    from .gem_snapref import MODE_LABELS, snapref_plan
else:
    from gem_snapref import ADAPTER as SNAPREF_ADAPTER
    from gem_snapref import MODE_LABELS, snapref_plan


def pixels(path, size, fit=False):
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    with Image.open(path) as raw:
        image = raw.convert("RGB")
        image = (
            ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)
            if fit
            else ImageOps.pad(
                image, size, method=Image.Resampling.LANCZOS, color="white"
            )
        )
        return torch.from_numpy(np.array(image).astype(np.float32) / 255.0)[None]


def reference_pixels(path):
    """Full reference picture as ComfyUI IMAGE [1, H, W, 3], aspect untouched.

    SnapRef shrinks the reference itself to at most 1 megapixel, so it must
    not be padded or cropped to the output size like the legacy VAE redraw.
    """
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    with Image.open(path) as raw:
        rgb = ImageOps.exif_transpose(raw).convert("RGB")
        return torch.from_numpy(np.asarray(rgb).astype(np.float32) / 255.0)[None]


def load_snapref_runtime():
    """Import the vendored upstream SnapRef nodes inside the ComfyUI interpreter."""
    import importlib.util
    import types

    folder = HERE / "snapref_runtime"
    entry = folder / "__init__.py"
    if not entry.is_file():
        raise RuntimeError("缺少内置 SnapRef 运行时，请更新工作台后重试")
    name = "chutu_snapref_runtime"
    loaded = sys.modules.get(name)
    if loaded is not None:
        return loaded
    # SnapRef only registers its browser routes when ComfyUI's PromptServer is
    # importable. The headless worker has no server; a temporary stub keeps the
    # import side-effect free and is removed right after loading.
    stub = types.ModuleType("server")

    class PromptServer:
        instance = None

    stub.__dict__["PromptServer"] = PromptServer
    added = "server" not in sys.modules
    if added:
        sys.modules["server"] = stub
    try:
        spec = importlib.util.spec_from_file_location(
            name, entry, submodule_search_locations=[str(folder)]
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("无法加载内置 SnapRef 运行时")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
        return module
    finally:
        if added:
            sys.modules.pop("server", None)


def apply_snapref(model, clip, vae, runtime, plan, read_image=reference_pixels):
    """Patch an Anima ModelPatcher with SnapRef v3 for one generation job."""
    refs = plan["refs"]
    first = read_image(refs[0][0])
    second = read_image(refs[1][0]) if len(refs) > 1 else None
    patched = runtime.SnapRef().apply(
        model=model,
        clip=clip,
        vae=vae,
        image=first,
        adapter=SNAPREF_ADAPTER,
        mode=plan["mode"],
        ref_in_uncond=False,
        ref_megapixels=1.0,
        strength=0.0,  # log-scale global attention stays trained; weights below are linear
        ref_caption="",
        ref_guidance_on=False,
        correction="apg",
        ref_end=1.0,
        image_2=second,
        image_3=None,
        use_batch=False,
        multi_layout="separate",
        weight_1=refs[0][1],
        weight_2=refs[1][1] if len(refs) > 1 else 1.0,
        weight_3=1.0,
        fidelity=plan["fidelity"],
        two_characters=plan["two_characters"],
    )
    if not isinstance(patched, (tuple, list)) or len(patched) != 1:
        raise RuntimeError("SnapRef 运行时返回了意外的模型输出")
    return patched[0]


def training_conditions(job, encode):
    """Keep conditions in image order. Comfy broadcasts a single shared prompt."""
    trigger = job["trigger"].strip()
    captions = job.get("captions") or [""]
    encoded = {}
    conditions = []
    for text in captions:
        text = text.strip()
        prompt = f"{trigger}, {text}" if text and text.casefold() != trigger.casefold() else trigger
        if prompt not in encoded:
            encoded[prompt] = encode(prompt)
        conditions.append(encoded[prompt])
    return conditions[:1] if len(encoded) == 1 else conditions


def train(job, model, clip, vae, base_model):
    import comfy.model_management as mm

    # Fused RMS+RoPE has no backward in comfy-kitchen 0.2.41. Only change
    # the isolated training process, not the user's ComfyUI server.
    import comfy.quant_ops
    import nodes
    import torch
    from comfy_extras.nodes_train import TrainLoraNode
    from comfy_kitchen.backends.eager.rope import rms_rope_split_half
    from safetensors.torch import save_file

    comfy.quant_ops.ck.rms_rope_split_half = rms_rope_split_half
    latents = []
    with torch.no_grad():
        encoder = nodes.CLIPTextEncode()
        positive = training_conditions(job, lambda text: encoder.encode(clip, text)[0])
        for index, path in enumerate(job["images"], 1):
            print(f"GEM:编码训练图片 {index} / {len(job['images'])}")
            (latent,) = nodes.VAEEncode().encode(
                vae, pixels(path, (job["resolution"],) * 2)
            )
            latents.append({"samples": latent["samples"].cpu()})
        mm.unload_all_models()
    print("GEM:准备 LoRA 训练")
    params = {
        "model": model,
        "batch_size": 1,
        "steps": job["steps"],
        "grad_accumulation_steps": 1,
        "learning_rate": job["lr"],
        "rank": job["rank"],
        "optimizer": "AdamW",
        "loss_function": "MSE",
        "seed": job["seed"],
        "training_dtype": "bf16",
        "lora_dtype": "fp32",
        "quantized_backward": False,
        "algorithm": "LoRA",
        "gradient_checkpointing": True,
        "checkpoint_depth": 2,
        "offloading": False,
        "existing_lora": "[None]",
        "bucket_mode": False,
        "bypass_mode": False,
    }
    result = TrainLoraNode.execute(
        latents=latents, positive=positive, **{k: [v] for k, v in params.items()}
    )
    losses = result[1]["loss"]
    if len(losses) != job["steps"] or not all(math.isfinite(x) for x in losses):
        raise RuntimeError("Training failed to converge")
    print("GEM:保存 LoRA")
    tensors = {k: v.detach().contiguous().cpu() for k, v in result[0].items()}
    if not any(".blocks.39." in k for k in tensors) or not any(
        "lora_up" in k and v.count_nonzero().item() for k, v in tensors.items()
    ):
        raise RuntimeError("Missing or empty trained weights")
    dest = Path(job["lora_dir"]) / job["output"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    save_file(
        tensors,
        str(tmp),
        metadata={
            "base_model": base_model,
            "trigger": job["trigger"],
            "steps": str(len(losses)),
        },
    )
    os.replace(tmp, dest)
    print("LORA:" + dest.name)


def render(job):
    config = job["runtime"]
    os.chdir(config["comfy"])
    sys.path.insert(0, os.getcwd())
    import comfy.options

    comfy.options.enable_args_parsing()
    import folder_paths
    import nodes
    import torch
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    for kind in ("diffusion_models", "text_encoders", "vae", "loras"):
        folder_paths.add_model_folder_path(
            kind, str(Path(config["models"]) / kind), is_default=True
        )
    graph = json.loads((HERE / "gem_workflow.json").read_text())
    by_id = {node["id"]: node for node in graph["nodes"]}

    def val(i):
        return by_id[i]["widgets_values"]

    with torch.no_grad():
        print("GEM:加载 " + val(1)[0])
        (model,) = nodes.UNETLoader().load_unet(*val(1))
        if len(model.model.diffusion_model.blocks) != 40:
            raise ValueError("Expected 40 transformer blocks")
        print("GEM:加载文本编码器和 VAE")
        (clip,) = nodes.CLIPLoader().load_clip(*val(2))
        (vae,) = nodes.VAELoader().load_vae(*val(3))
    if job["mode"] == "train":
        return train(job, model, clip, vae, Path(val(1)[0]).stem)
    w, h = map(int, job["size"].split("x"))
    val(4)[0] = job["prompt"]
    val(5)[0] = job["negative"]
    val(6)[:] = [w, h, 1]
    val(7)[:4] = [job["seed"], "fixed", job["steps"], job["cfg"]]
    val(9)[0] = "Anima-Gem/studio-" + secrets.token_hex(8)
    with torch.inference_mode():
        if job["lora"]:
            print("GEM:应用 Anima LoRA")
            import comfy.sd
            import comfy.utils

            path = Path(job["lora_dir"]) / job["lora"]
            weights = comfy.utils.load_torch_file(str(path), safe_load=True)
            model, _ = comfy.sd.load_lora_for_models(
                model, None, weights, job["weight"], 0
            )
            if not model.patches:
                raise RuntimeError("No matching LoRA layers")
        print("GEM:理解提示词")
        (pos,) = nodes.CLIPTextEncode().encode(clip, *val(4))
        (neg,) = nodes.CLIPTextEncode().encode(clip, *val(5))
        plan = snapref_plan(job)
        if plan is not None:
            label = MODE_LABELS[plan["mode"]]
            strengths = " + ".join(f"{weight:.2f}" for _, weight in plan["refs"])
            print(
                f"GEM:SnapRef v3 · {label} · 强度 {strengths} · Fidelity {plan['fidelity']:.2f}"
                + (" · 双人" if plan["two_characters"] else "")
            )
            runtime = load_snapref_runtime()
            model = apply_snapref(model, clip, vae, runtime, plan)
        legacy_reference = (
            job.get("ref_engine", "img2img") == "img2img" and bool(job.get("reference"))
        )
        if legacy_reference:
            print("GEM:编码人设图")
            (latent,) = nodes.VAEEncode().encode(
                vae, pixels(job["reference"], (w, h), fit=True)
            )
            val(7)[6] = job["denoise"]
        else:
            (latent,) = nodes.EmptyLatentImage().generate(*val(6))
        scale = int(job.get("upscale", 1) or 1)
        if scale not in (1, 2, 4):
            scale = 1
        count = max(1, min(20, int(job.get("count", 1) or 1)))
        target_w, target_h = w * scale, h * scale
        up_model = None
        if scale > 1:
            try:
                upscale_dir = Path(config["comfy"]) / "models/upscale_models"
                models = sorted(
                    p for p in upscale_dir.glob("*")
                    if p.is_file() and p.suffix.lower() in {".pth", ".safetensors", ".pt", ".ckpt"}
                ) if upscale_dir.is_dir() else []
                if models:
                    from comfy_extras.nodes_upscale_model import (
                        ImageUpscaleWithModel,
                        UpscaleModelLoader,
                    )
                    (up_model,) = UpscaleModelLoader().load_model(models[0].name)
            except Exception:
                logger.exception("加载放大模型失败，改用图像缩放")
                up_model = None

        base_seed, _, steps, cfg, sampler, schedule, denoise = val(7)
        if plan is not None:
            # SnapRef v3 model card: CFG 4.5 · Euler / simple · 28 steps · Strength 1.0 · Fidelity 1.0.
            schedule = "simple"
        for idx in range(count):
            cur_seed = (base_seed + idx) % (2**32)
            val(9)[0] = "Anima-Gem/studio-" + secrets.token_hex(8)
            print(f"GEM:开始绘制（第 {idx + 1} / {count} 张）" if count > 1 else "GEM:开始绘制")
            (lat,) = nodes.KSampler().sample(
                model, cur_seed, steps, cfg, sampler, schedule, pos, neg, latent, denoise
            )
            print(f"GEM:解码并保存第 {idx + 1} / {count} 张" if count > 1 else "GEM:解码并保存图片")
            (image,) = nodes.VAEDecode().decode(vae, lat)
            if not torch.isfinite(image).all() or image.std() < 0.001:
                raise RuntimeError("Invalid image")
            if scale > 1:
                print(f"GEM:高清放大至 {scale}× ({target_w}×{target_h})")
                upscaled = None
                if up_model is not None:
                    try:
                        (upscaled,) = ImageUpscaleWithModel().upscale(up_model, image)
                        (upscaled,) = nodes.ImageScale().upscale(upscaled, "lanczos", target_w, target_h, "disabled")
                    except Exception:
                        logger.exception("模型放大失败，改用图像缩放")
                        up_model = None
                        upscaled = None
                if upscaled is None:
                    import numpy as np
                    from PIL import ImageFilter
                    arr = (image[0].detach().cpu().clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
                    pil = Image.fromarray(arr)
                    pil = pil.resize((target_w, target_h), Image.Resampling.LANCZOS)
                    pil = pil.filter(ImageFilter.UnsharpMask(radius=1.1, percent=115, threshold=3))
                    image = torch.from_numpy(np.array(pil).astype(np.float32) / 255.0)[None]
                else:
                    image = upscaled
            extra = {
                "gem": {
                    "lora": job["lora"],
                    "weight": job["weight"],
                    "reference": bool(job["reference"]),
                    "denoise": denoise,
                    "method": "snapref" if job.get("ref_engine") == "snapref" else "img2img",
                }
            }
            if extra["gem"]["method"] == "snapref":
                extra["gem"].update(
                    snap_mode=job.get("snap_mode", "cs"),
                    snap_strength=job.get("snap_strength", 1.0),
                    snap_strength_2=job.get("snap_strength_2", 1.0),
                    snap_fidelity=job.get("snap_fidelity", 1.0),
                    snap_two=bool(job.get("snap_two", False)),
                    snap_references=len(plan["refs"]) if plan is not None else 0,
                )
            if job["reference"] or job["lora"] or scale > 1 or count > 1:
                extra["gem"]["settings"] = {
                    key: job[key]
                    for key in ("prompt", "negative", "size", "steps", "cfg")
                }
                extra["gem"]["settings"]["seed"] = cur_seed
                extra["gem"]["settings"]["upscale"] = scale
            else:
                extra["workflow"] = graph
            result = nodes.SaveImage().save_images(image, *val(9), extra_pnginfo=extra)
            item = result["ui"]["images"][0]
            dest = (
                Path(folder_paths.get_output_directory())
                / item["subfolder"]
                / item["filename"]
            )
            with Image.open(dest) as im:
                assert im.size == (target_w, target_h)
            print("PNG:" + dest.name)


if __name__ == "__main__":
    try:
        render(json.loads(Path(sys.argv.pop(1)).read_text()))
    except Exception as error:
        print("FAIL:" + str(error).splitlines()[0][:300], flush=True)
        raise
