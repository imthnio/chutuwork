"""Opt-in Musubi Ref2VA one-frame LoRA training in a separate source tree."""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

REV = "f8a1b03794a49239a3539015075f5123d6c07d66"
DIGEST = "1bc83c3f1ae5d5eccbcddcbcce3561304bde8f3a76fa6f82569b806c8c14b991"
SCRIPTS = ("minimax_h3_cache_latents.py", "minimax_h3_cache_text_encoder_outputs.py",
           "minimax_h3_train_network.py")


def source(root):
    return root / "extensions" / ("h3-musubi-" + REV[:12])


def metadata():
    folders = [
        Path(base) / org / "MiniMax-H3"
        for org in ("MiniMax", "MiniMaxAI")
        for base in ("/.autodl", "/.autodl-model/data")
    ]
    if os.getenv("H3_CONFIG_DIR"):
        folders.insert(0, Path(os.environ["H3_CONFIG_DIR"]))
    for p in folders:
        if all((p / f).is_file() for f in ("processor/tokenizer.json", "processor/preprocessor_config.json",
                                           "text_encoder/config.json")):
            return str(p.resolve())
    return ""


def extract(root, data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected Musubi archive")
    dest = source(root)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "trainer"
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for entry in archive:
                if not entry.isfile():
                    continue
                path = Path(entry.name).relative_to("musubi-tuner-" + REV)
                if ".." in path.parts or (path.parts[0] != "src" and str(path) not in SCRIPTS):
                    continue
                target = folder / path
                target.parent.mkdir(parents=True, exist_ok=True)
                src = archive.extractfile(entry)
                if src is None:
                    continue
                with src, target.open("xb") as out:
                    shutil.copyfileobj(src, out)
        if not all((folder / f).is_file() for f in SCRIPTS):
            raise ValueError("Incomplete Musubi source")
        folder.rename(dest)


def prepare(root):
    if all((source(root) / name).is_file() for name in SCRIPTS):
        return
    print("H3:2:安装独立 H3 训练脚本（约 3.4 MB）", flush=True)
    url = "https://codeload.github.com/kohya-ss/musubi-tuner/tar.gz/" + REV
    for prefix in ("", "https://gh-proxy.com/", "https://hk.gh-proxy.com/"):
        try:
            with urllib.request.urlopen(prefix + url, timeout=25) as response:
                data = response.read(8 * 1024**2)
            extract(root, data)
            return
        except (OSError, ValueError):
            continue
    print("FAIL:无法获取或校验训练脚本，请检查 GitHub 连接", flush=True)
    raise RuntimeError("H3 training scripts unavailable")


def train(job):
    root, work = Path(job["root"]), Path(job["output"]).parent
    prepare(root)
    models = job["models"]
    dataset = work / "dataset.toml"
    items = work / "items.jsonl"
    resolution = job["resolution"]
    dataset.write_text(f"""[general]
resolution = [{resolution}, {resolution}]
batch_size = 1
enable_bucket = true
bucket_no_upscale = false
[[datasets]]
image_jsonl_file = {json.dumps(str(items))}
cache_directory = {json.dumps(str(work / "cache"))}
""")
    task = job.get("task", "t2va")
    if task not in ("t2va", "ref2va"):
        task = "t2va"
    with items.open("w") as stream:
        targets = job["images"] if job.get("targets_only") else job["images"][1:]
        for i, path in enumerate(targets):
            caption = job["captions"][i] if job["captions"] else ""
            if task == "t2va":
                # Pure trigger-word training: works without a reference image at inference time.
                row = {"image_path": path,
                       "caption": f"{job['trigger']}, Japanese anime. {caption} Silent still."}
            else:
                row = {"image_path": path, "references": [{"type": "image", "path": job["images"][0]}],
                       "caption": f"<Picture 1> shows the character. {job['trigger']}, Japanese anime. {caption} Silent still."}
            stream.write(json.dumps(row) + "\n")

    env = dict(os.environ, PYTHONPATH=str(source(root) / "src"), HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", H3_CONFIG_DIR=job["metadata"])
    args = ["--dataset_config", str(dataset), "--task", task, "--one_frame"]

    def stage(percent, label, cmd, flags):
        print(f"H3:{percent}:{label}", flush=True)
        subprocess.run([sys.executable, "-u", *cmd, *args, *flags], check=True, cwd=source(root), env=env)

    stage(5, "编码训练图与设定图", [SCRIPTS[0]],
          ["--video_vae", models["video"], "--audio_vae", models["audio"], "--cache_seed", "42"])
    uncond = str(work / "uncond.safetensors")
    # Use the local H3 processor and special tokens, without querying the Hub.
    loader = ("import os; import musubi_tuner.minimax_h3.text_encoder as te; "
              "te.H3_REPO_ID=os.environ['H3_CONFIG_DIR']; "
              "from musubi_tuner.minimax_h3_cache_text_encoder_outputs import main; main()")
    stage(15, "缓存角色与文字特征", ["-c", loader],
          ["--text_encoder", models["clip"], "--uncond_output", uncond, "--text_encoder_blocks_to_swap", "50"])
    rank = str(job["rank"])
    # 官方推荐配方使用 AdamW8bit，并交换 48 块以降低显存占用。
    stage(30, "加载 Ref2VA 训练权重", [SCRIPTS[2]], [
        "--video_only", "--dit", models["dit"], "--network_module", "networks.lora_minimax_h3",
        "--network_dim", rank, "--network_alpha", rank, "--sdpa", "--mixed_precision", "bf16",
        "--gradient_checkpointing", "--save_precision", "bf16", "--optimizer_type", "adamw8bit",
        "--blocks_to_swap", "48", "--learning_rate", str(job["lr"]), "--max_train_steps", str(job["steps"]),
        "--output_dir", str(work), "--output_name", "trained", "--h3_guidance_loss_scale", "4.0",
        "--h3_guidance_loss_sigma_min", "0.15", "--h3_guidance_loss_uncond_cache", uncond,
        "--max_data_loader_n_workers", "0",
    ])
    import torch
    from safetensors import safe_open

    with safe_open(job["output"], framework="pt", device="cpu") as weights:
        names = weights.keys()
        layers = [k for k in names if k.endswith("lora_up.weight")]
        if not layers or not all(torch.isfinite(weights.get_tensor(k)).all() for k in layers):
            raise RuntimeError("Invalid LoRA tensors")
        if not any(weights.get_tensor(k).count_nonzero().item() for k in layers):
            raise RuntimeError("Empty LoRA tensors")


if __name__ == "__main__":
    train(json.loads(Path(sys.argv[1]).read_text()))
