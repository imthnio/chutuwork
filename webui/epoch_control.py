"""Cooperative epoch stop for the single-process Musubi runner."""
import inspect
import math
import re
import textwrap
from pathlib import Path

STEPS = re.compile(r"steps:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([\d:]+)<")
EPOCH = re.compile(r"epoch\s+(\d+)/(\d+)", re.IGNORECASE)


def update_progress(status, line):
    # Musubi prints a second tqdm bar inside each scheduled preview. Its
    # "Denoising steps" must never overwrite training steps or the epoch ETA.
    preview = re.search(r"Denoising steps:\s*(\d+)%", line)
    if preview:
        status["sample_progress"] = min(100, int(preview[1]))
        return
    epoch = EPOCH.search(line)
    if epoch:
        status.pop("sample_progress", None)
        status["epoch"], status["total_epochs"] = map(int, epoch.groups())
        status["epoch_progress"] = 0
    match = STEPS.search(line)
    if not match:
        return
    status.pop("sample_progress", None)
    step, total = map(int, match.groups()[:2])
    if not total or step > total:
        return
    elapsed = 0
    for part in match[3].split(":"):
        elapsed = elapsed * 60 + int(part)
    epochs = status.get("total_epochs") or 0
    if not epochs:
        return
    per_epoch = math.ceil(total / epochs)
    current = max(status.get("epoch", 0), math.ceil(step / per_epoch), 1)
    within = max(0, step - (current - 1) * per_epoch)
    status.update(step=step, total_steps=total, epoch=current,
                  epoch_progress=min(100, int(within * 100 / per_epoch)),
                  progress=min(99, 20 + int(80 * step / total)))
    if elapsed and step:
        rate = elapsed / step
        status.update(eta_seconds=round(rate * (total - step)),
                      epoch_seconds=round(rate * max(0, min(total, current * per_epoch) - step)))


def enable_epoch_stop(trainer, flag: Path):
    """Patch only this subprocess. Break before the NEXT epoch, then use native final save."""
    method = "_run_training_loop" if hasattr(trainer, "_run_training_loop") else "train"
    original = getattr(trainer, method)
    source = textwrap.dedent(inspect.getsource(original))
    marker = "    for epoch in range(epoch_to_start, num_train_epochs):"
    if (source.count(marker) != 1 or "save_model(ckpt_name, network, global_step, num_train_epochs" not in source
            or original.__closure__):
        print("[KREA] epoch-stop unsupported", flush=True)
        return False

    def stop_requested(completed):
        if completed <= 0 or not flag.exists():
            return False
        # 标记文件可能尚在写入或为空，不能让它中断训练。
        try:
            return int(flag.read_text().strip()) <= completed
        except (OSError, ValueError):
            return False

    # Keep Musubi's optimizer, scheduler, sampling, state and checkpoint logic intact.
    guard = """
        if _krea_requested(epoch):
            num_train_epochs = epoch
            metadata["ss_num_epochs"] = str(epoch)
            print(f"[KREA] completed-epoch={epoch}", flush=True)
            break
"""
    namespace = dict(original.__globals__, _krea_requested=stop_requested)
    exec(compile(source.replace(marker, marker + guard), inspect.getfile(original), "exec"), namespace)  # noqa: S102 - installed trainer source only
    setattr(trainer, method, namespace[method])
    print("[KREA] epoch-stop ready", flush=True)
    return True
