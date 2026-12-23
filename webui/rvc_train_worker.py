"""Standalone RVC v2 voice-training worker.

Runs inside the isolated RVC virtual environment so training dependencies
never collide with the WebUI or image-generation environments. Progress is
emitted using the ``AUDIO:<percent>:<message>`` protocol consumed by
``webui/audio_backend.py``.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

EPOCH_PATTERNS = (
    re.compile(r"====>\s*Epoch:\s*(\d+)", re.IGNORECASE),
    re.compile(r"Train\s+Epoch:\s*(\d+)", re.IGNORECASE),
)
SR_MAP = {"40k": 40000, "48k": 48000}


def progress(percent: int, message: str) -> None:
    print(f"AUDIO:{max(0, min(100, int(percent)))}:{message}", flush=True)


def _run_step(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    label: str,
    on_line=None,
) -> None:
    print(f"[音色训练] {label}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if line:
                print(line, flush=True)
                if on_line is not None:
                    on_line(line)
        rc = proc.wait()
    except BaseException:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise
    if rc:
        raise RuntimeError(f"{label} 失败（退出码 {rc}）")


def _write_filelist(rvc_dir: Path, exp_dir: Path, sr: str) -> int:
    gt_wavs_dir = exp_dir / "0_gt_wavs"
    feature_dir = exp_dir / "3_feature768"
    f0_dir = exp_dir / "2a_f0"
    f0nsf_dir = exp_dir / "2b-f0nsf"
    if not all(d.is_dir() for d in (gt_wavs_dir, feature_dir, f0_dir, f0nsf_dir)):
        raise RuntimeError("特征提取输出不完整，请检查参考音频是否清晰且包含有效人声")
    names = (
        {p.name.split(".")[0] for p in gt_wavs_dir.iterdir() if p.is_file()}
        & {p.name.split(".")[0] for p in feature_dir.iterdir() if p.is_file()}
        & {p.name.split(".")[0] for p in f0_dir.iterdir() if p.is_file()}
        & {p.name.split(".")[0] for p in f0nsf_dir.iterdir() if p.is_file()}
    )
    if not names:
        raise RuntimeError("没有可用于训练的有效音频切片，请上传更长、更清晰的干声素材（建议至少 10 秒以上）")
    lines = [
        f"{gt_wavs_dir}/{name}.wav|{feature_dir}/{name}.npy|{f0_dir}/{name}.wav.npy|{f0nsf_dir}/{name}.wav.npy|0"
        for name in sorted(names)
    ]
    mute_wav = rvc_dir / "logs" / "mute" / "0_gt_wavs" / f"mute{sr}.wav"
    mute_feat = rvc_dir / "logs" / "mute" / "3_feature768" / "mute.npy"
    mute_f0 = rvc_dir / "logs" / "mute" / "2a_f0" / "mute.wav.npy"
    mute_f0nsf = rvc_dir / "logs" / "mute" / "2b-f0nsf" / "mute.wav.npy"
    if all(p.is_file() for p in (mute_wav, mute_feat, mute_f0, mute_f0nsf)):
        for _ in range(2):
            lines.append(f"{mute_wav}|{mute_feat}|{mute_f0}|{mute_f0nsf}|0")
    random.shuffle(lines)
    (exp_dir / "filelist.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(names)


def _write_config(rvc_dir: Path, exp_dir: Path, sr: str) -> None:
    rel = f"v1/{sr}.json" if sr == "40k" else f"v2/{sr}.json"
    src = rvc_dir / "configs" / rel
    if not src.is_file():
        raise RuntimeError(f"缺少 RVC 训练配置文件: configs/{rel}")
    data = json.loads(src.read_text(encoding="utf-8"))
    (exp_dir / "config.json").write_text(json.dumps(data, ensure_ascii=False, indent=4, sort_keys=True) + "\n", encoding="utf-8")


def _find_index(candidates: list[Path]) -> Path | None:
    found: list[Path] = []
    for folder in candidates:
        if folder.is_dir():
            found.extend(p for p in folder.glob("*.index") if p.is_file() and p.stat().st_size > 128)
    if not found:
        return None
    found.sort(key=lambda p: (not p.name.startswith("added_"), -p.stat().st_mtime))
    return found[0]


def run_job(payload: dict) -> None:
    rvc_dir = Path(payload["rvc_dir"]).resolve()
    dataset_dir = Path(payload["dataset_dir"]).resolve()
    exp_name = str(payload["exp_name"])
    sr = str(payload.get("sr") or "40k")
    if sr not in SR_MAP:
        raise RuntimeError(f"不支持的采样率: {sr}")
    epochs = max(5, min(500, int(payload.get("epochs") or 60)))
    batch_size = max(1, min(32, int(payload.get("batch_size") or 8)))
    save_every = max(1, min(epochs, int(payload.get("save_every") or min(20, epochs))))
    f0_method = str(payload.get("f0_method") or "rmvpe")
    cache_gpu = 1 if payload.get("cache_gpu") else 0
    out_model = Path(payload["output_model"]).resolve()
    out_index = Path(payload["output_index"]).resolve()

    import torch

    use_cuda = torch.cuda.is_available()
    is_half = "True" if use_cuda else "False"
    n_cpu = max(1, min(8, os.cpu_count() or 2))

    exp_dir = rvc_dir / "logs" / exp_name
    outside_index_dir = exp_dir / "_index_out"
    weights_dir = rvc_dir / "assets" / "weights"
    exp_dir.mkdir(parents=True, exist_ok=True)
    outside_index_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, PYTHONUTF8="1", PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PYTHONPATH=str(rvc_dir))
    py = sys.executable

    try:
        progress(14, "正在切分与重采样训练音频…")
        _run_step(
            [py, "-P", "train/preprocess.py", str(dataset_dir), str(SR_MAP[sr]), str(n_cpu), str(exp_dir), "False", "3.0"],
            cwd=rvc_dir, env=env, label="数据切分与重采样",
        )

        progress(26, f"正在提取音高特征（{f0_method.upper()}）…")
        if use_cuda and f0_method == "rmvpe":
            f0_cmd = [py, "-P", "train/dataset/extract_f0.py", "cuda", "1", "0", "0", str(exp_dir), is_half]
        else:
            f0_cmd = [py, "-P", "train/dataset/extract_f0.py", "cpu", str(exp_dir), str(n_cpu), f0_method]
        _run_step(f0_cmd, cwd=rvc_dir, env=env, label="音高 F0 提取")

        progress(38, "正在提取 HuBERT 语音特征…")
        if use_cuda:
            feat_cmd = [py, "-P", "train/dataset/extract_hubert_feature.py", "cuda", "1", "0", "0", str(exp_dir), "v2", is_half]
        else:
            feat_cmd = [py, "-P", "train/dataset/extract_hubert_feature.py", "cpu", "1", "0", str(exp_dir), "v2", "False"]
        _run_step(feat_cmd, cwd=rvc_dir, env=env, label="HuBERT 特征提取")

        slice_count = _write_filelist(rvc_dir, exp_dir, sr)
        _write_config(rvc_dir, exp_dir, sr)
        progress(45, f"已生成 {slice_count} 段有效切片，开始训练 RVC 音色模型（共 {epochs} 轮）…")

        pg = rvc_dir / "assets" / "pretrained_v2" / f"f0G{sr}.pth"
        pd = rvc_dir / "assets" / "pretrained_v2" / f"f0D{sr}.pth"
        train_cmd = [
            py, "-P", "train/train.py",
            "-e", exp_name,
            "-sr", sr,
            "-f0", "1",
            "-bs", str(batch_size),
            "-te", str(epochs),
            "-se", str(save_every),
            "-l", "1",
            "-c", str(cache_gpu),
            "-sw", "0",
            "-v", "v2",
        ]
        if use_cuda:
            train_cmd += ["-g", "0"]
        if pg.is_file():
            train_cmd += ["-pg", f"assets/pretrained_v2/f0G{sr}.pth"]
        if pd.is_file():
            train_cmd += ["-pd", f"assets/pretrained_v2/f0D{sr}.pth"]

        def _on_train_line(line: str) -> None:
            for pattern in EPOCH_PATTERNS:
                match = pattern.search(line)
                if match:
                    ep = max(1, min(epochs, int(match.group(1))))
                    pct = 45 + int(45 * ep / epochs)
                    progress(pct, f"正在训练音色模型（Epoch {ep}/{epochs}）…")
                    return

        _run_step(train_cmd, cwd=rvc_dir, env=env, label="训练 RVC 音色模型", on_line=_on_train_line)

        trained_pth = weights_dir / f"{exp_name}.pth"
        if not trained_pth.is_file() or trained_pth.stat().st_size < 1024:
            raise RuntimeError("训练结束但未找到导出的音色权重文件，请查看运行日志")

        progress(92, "正在构建特征检索索引（.index）…")
        try:
            _run_step(
                [py, "-P", "train/train_index.py", exp_name, "v2", str(outside_index_dir), str(n_cpu), "single"],
                cwd=rvc_dir, env=env, label="训练 FAISS 检索索引",
            )
        except RuntimeError as exc:
            print(f"[音色训练] 索引构建跳过（不影响 .pth 模型使用）：{exc}", flush=True)

        progress(96, "正在保存音色模型到音色库…")
        out_model.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(trained_pth, out_model)
        index_file = _find_index([outside_index_dir, exp_dir])
        if index_file is not None:
            shutil.copy2(index_file, out_index)
        progress(99, "音色模型训练完成")
    finally:
        shutil.rmtree(exp_dir, ignore_errors=True)
        (weights_dir / f"{exp_name}.pth").unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("AUDIO_ERROR:用法错误：缺少训练任务配置文件", flush=True)
        return 2
    try:
        payload = json.loads(Path(args[0]).read_text(encoding="utf-8"))
        run_job(payload)
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"AUDIO_ERROR:{exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
