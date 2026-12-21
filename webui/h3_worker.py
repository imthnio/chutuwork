"""MiniMax H3 Ref2VA. Runs only in the isolated ComfyUI interpreter."""

import gc
import json
import logging
import os
import sys
from pathlib import Path

if __package__:
    from .h3_cadence import export
else:
    from h3_cadence import export

logger = logging.getLogger(__name__)

# Comfy-Org 的 H3 R2V 模板说明：参考素材较多时 beta / normal 调度器通常比 simple 更稳。
SCHEDULER = "beta"

def report(percent, message):
    print(f"H3:{percent}:{message}", flush=True)


def previewer(job):
    """Decode sparse time positions of the current denoised prediction."""
    import torch
    from comfy.latent_formats import MiniMaxH3Video
    from comfy.taesd.taehv import TAEHV
    from PIL import Image
    from safetensors.torch import load_file

    tiny = None
    if Path(job["decoder"]).is_file():
        try:
            tiny = TAEHV(24, parallel=True)
            tiny.load_state_dict(load_file(job["decoder"]))
            tiny = tiny.eval().half().cuda()
        except Exception:
            logger.exception("H3 轻量预览不可用，改用低清预览")
            tiny = None

    def write(x0, index):
        nonlocal tiny
        video = x0.unbind()[0] if x0.is_nested else x0
        # The first token in each 5-token group is an independently decodable frame.
        slots = list(range(0, video.shape[2], 5))
        if len(slots) > 12:
            slots = [slots[round(i*(len(slots)-1)/11)] for i in range(12)]
        z = video[0, :, slots].movedim(1, 0).contiguous()
        if tiny is not None:
            try:
                raw = torch.cat([tiny.decode(part.half().unsqueeze(2))[:, :, 0]
                                 for part in z.split(2)]).movedim(1, -1)
            except RuntimeError as exc:
                print("H3 preview fallback:", exc)
                tiny = None
        if tiny is None:
            rgb = torch.tensor(MiniMaxH3Video.latent_rgb_factors)
            raw = (z.float().cpu().movedim(1, -1) @ rgb + 1) / 2
        frames = []
        for arr in raw.clamp(0, 1).mul(255).byte().cpu().numpy():
            im = Image.fromarray(arr)
            scale = min(448/im.width, 360/im.height)
            frames.append(im.resize((round(im.width*scale), round(im.height*scale)), Image.Resampling.BILINEAR))
        frames[0].save(job["preview"], "WEBP", save_all=True, append_images=frames[1:],
                       quality=78, method=1, duration=220, loop=0)
        print(f"PREVIEW:{index}", flush=True)

    return write


def reference_frames(path, limit, width, height):
    """Sample by presentation time so low frame rates keep their original speed."""
    import av
    import numpy as np

    target_area = max(352 * 352, min(width * height, 640 * 352))
    kind = "matroska" if Path(path).suffix.lower() == ".webm" else "mov"
    with av.open(path, format=kind, options={"protocol_whitelist": "file"}) as container:
        if not container.streams.video:
            raise ValueError("Missing video stream")
        stream = container.streams.video[0]
        fps = float(stream.average_rate or 24)
        if not 0 < fps <= 1000:
            raise ValueError("Invalid video rate")
        frames = []
        first_time = None
        for index, frame in enumerate(container.decode(video=0)):  # pyright: ignore[reportAttributeAccessIssue]
            if not index:
                first_time = frame.time
                scale = min(1.0, (target_area / (frame.width * frame.height)) ** 0.5)
                rw = max(32, round(frame.width * scale / 32) * 32)
                rh = max(32, round(frame.height * scale / 32) * 32)
                if rw * rh > 2 * target_area:
                    raise ValueError("Unsupported aspect ratio")
            elapsed = index / fps if first_time is None or frame.time is None else frame.time - first_time
            slot = round(elapsed * 24)
            if slot < len(frames):
                continue
            if frames:
                frames.extend([frames[-1]] * (min(limit, slot) - len(frames)))
            if len(frames) >= limit:
                break
            frames.append(frame.reformat(width=rw, height=rh, format="rgb24").to_ndarray())
            if len(frames) == limit:
                break
        if frames:
            duration = (elapsed + 1 / fps) * 24
            count = max(0, min(limit, round(duration)))
            frames.extend([frames[-1]] * max(0, count - len(frames)))
            del frames[count:]
        if len(frames) < 5:
            raise ValueError("Reference video too short")
        result = np.stack(frames).astype(np.float32)
        result /= 255.0
        return result


def render(job):
    os.chdir(job["comfy"])
    sys.path.insert(0, os.getcwd())
    import comfy.options
    comfy.options.enable_args_parsing()
    import nodes

    # isort: split
    import av
    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    import numpy as np
    import torch
    from comfy_extras.nodes_audio import VAEDecodeAudio
    from comfy_extras.nodes_custom_sampler import (
        BasicGuider,
        BasicScheduler,
        KSamplerSelect,
        RandomNoise,
    )
    from comfy_extras.nodes_minimax_h3 import (
        MiniMaxH3ImageToVideo,
        MiniMaxH3ReferenceToVideo,
    )
    from comfy_extras.nodes_video import CreateVideo
    from PIL import Image, ImageOps

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    paths = job["models"]

    def vae(name):
        weights = comfy.utils.load_torch_file(paths[name], safe_load=True)
        result = comfy.sd.VAE(sd=weights)
        result.throw_exception_if_invalid()
        return result

    def release():
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()

    def step(index, x0, x, total):
        nonlocal preview
        value = index + 1
        report(20 + int(68 * value / total), f"生成画面与声音 · {value} / {total} 步")
        if preview is not None:
            try:
                preview(x0, value)
            except Exception:
                logger.exception("H3 预览异常，本次继续生成原片")
                preview = None

    with torch.inference_mode():
        first_path, last_path = job.get("first_frame", ""), job.get("last_frame", "")
        keyed = bool(first_path or last_path)

        def load_frame(path):
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                return torch.from_numpy(np.array(rgb)).float()[None] / 255

        report(3, "加载视频 VAE 和首尾帧" if keyed else "加载视频 VAE 和参考图" if job["images"] else "加载视频 VAE")
        video_vae = vae("video")
        first_frame = load_frame(first_path) if first_path else None
        last_frame = load_frame(last_path) if last_path else None
        refs = {}
        for i, path in enumerate([] if keyed else job["images"]):
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                refs[f"ref_image_{i}"] = torch.from_numpy(np.array(rgb)).float()[None] / 255
        w, h = map(int, job["size"].split("x"))
        ref_videos = {}
        if job.get("ref_video") and not keyed:
            report(5, "抽取参考视频 24 fps 帧")
            try:
                frames = reference_frames(job["ref_video"], min(job["frames"], 124), w, h)
            except (OSError, ValueError, av.error.FFmpegError) as exc:  # pyright: ignore[reportAttributeAccessIssue]
                print("FAIL:无法读取参考视频，请选择至少 5 帧的有效 MP4、WebM 或 MOV 视频", flush=True)
                raise ValueError("Invalid reference video") from exc
            ref_videos["ref_video_0"] = torch.from_numpy(frames)
            del frames
        report(6, "加载 Qwen3-VL，理解首尾帧与分镜" if keyed else "加载 Qwen3-VL，理解人设与分镜" if (refs or ref_videos) else "加载 Qwen3-VL，理解视频分镜")
        clip = comfy.sd.load_clip(ckpt_paths=[paths["clip"]], clip_type=comfy.sd.CLIPType.MINIMAX)
        if keyed:
            # FL2VA：首帧 / 尾帧作为关键帧条件注入（t2va 同一节点，可只给其中一帧）。
            pos, latent = MiniMaxH3ImageToVideo.execute(
                clip, video_vae, job["text"], w, h, job["frames"],
                first_frame=first_frame, last_frame=last_frame,
            )
        else:
            pos, latent = MiniMaxH3ReferenceToVideo.execute(
                clip, job["text"], w, h, job["frames"], vae=video_vae,
                ref_images=refs, ref_videos=ref_videos,
            )
        del clip, refs, ref_videos, first_frame, last_frame
        release()
        report(15, "加载 MiniMax H3 Ref2VA")
        model = comfy.sd.load_diffusion_model(paths["dit"])
        if job.get("lora"):
            report(18, "应用 H3 LoRA")
            weights = comfy.utils.load_torch_file(job["lora"], safe_load=True)
            model, _ = comfy.sd.load_lora_for_models(model, None, weights, job["weight"], 0)
            if not model.patches:
                print("FAIL:没有匹配的层，请使用 H3 Ref2VA 兼容的 LoRA")
                raise ValueError("Incompatible LoRA")
            del weights
        report(20, "开始采样")
        preview = previewer(job)
        noise = RandomNoise.execute(job["seed"])[0]
        guider = BasicGuider.execute(model, pos)[0]
        sampler = KSamplerSelect.execute("res_multistep")[0]
        sigmas = BasicScheduler.execute(model, SCHEDULER, job["steps"], 1.0)[0]
        samples = {"samples": guider.sample(
            noise.generate_noise(latent), latent["samples"], sampler, sigmas,
            callback=step, disable_pbar=True, seed=job["seed"],
        ).to(mm.intermediate_device())}
        del model, pos, latent, guider, preview
        release()
        report(90, "解码动画帧")
        frames = nodes.VAEDecode().decode(video_vae, samples)[0]
        del video_vae
        release()
        report(96, "合成 MP4")
        audio = VAEDecodeAudio.execute(vae("audio"), samples)[0] if job["audio"] else None
        movie = CreateVideo.execute(frames, 24, audio, bit_depth=8, chroma_subsampling="420")[0]
        movie.save_to(job["output"])
        with av.open(job["output"]) as container:
            video = container.streams.video[0]
            if (video.width, video.height, video.frames) != (w, h, job["frames"]):
                raise RuntimeError("Unexpected video dimensions or duration")
            if job["audio"] and not container.streams.audio:
                raise RuntimeError("Missing audio")
        if job["hold"] > 1:
            report(99, "导出日漫分拍版，保留原片")
            export(job["output"], str(Path(job["output"]).with_name("held.mp4")), job["hold"])


if __name__ == "__main__":
    job_path = sys.argv.pop()
    render(json.loads(Path(job_path).read_text()))
