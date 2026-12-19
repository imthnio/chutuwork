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


def train(job, model, clip, vae):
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
            "base_model": "Anima-Gem-2.9B-v1",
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
    for kind in ("diffusion_models", "text_encoders", "vae"):
        folder_paths.add_model_folder_path(
            kind, str(Path(config["models"]) / kind), is_default=True
        )
    graph = json.loads((HERE / "gem_workflow.json").read_text())
    by_id = {node["id"]: node for node in graph["nodes"]}

    def val(i):
        return by_id[i]["widgets_values"]

    with torch.no_grad():
        print("GEM:加载 Anima-Gem 2.9B")
        (model,) = nodes.UNETLoader().load_unet(*val(1))
        if len(model.model.diffusion_model.blocks) != 40:
            raise ValueError("Expected 40 transformer blocks")
        print("GEM:加载文本编码器和 VAE")
        (clip,) = nodes.CLIPLoader().load_clip(*val(2))
        (vae,) = nodes.VAELoader().load_vae(*val(3))
    if job["mode"] == "train":
        return train(job, model, clip, vae)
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
        if job["reference"]:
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
                }
            }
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
    render(json.loads(Path(sys.argv.pop(1)).read_text()))
