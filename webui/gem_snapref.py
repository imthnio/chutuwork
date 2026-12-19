"""Pinned SnapRef v3 runtime metadata and pure request planning for Anima-Gem.

The adapter is a reference model, not a normal LoRA: it must be applied through the
vendored SnapRef runtime (``snapref_runtime/``) rather than ``load_lora_for_models``.
This module has no torch or ComfyUI imports so the web process and tests can use it.
"""

from __future__ import annotations

import math
from typing import Any

# Upstream ArcAnima/SnapRef commit 17f91ee098db14f203b81faa06d39c219fc8d312,
# directory comfyui_nodes/snapref (Apache-2.0). The files are copied verbatim.
UPSTREAM_COMMIT = "17f91ee098db14f203b81faa06d39c219fc8d312"
RUNTIME_FILES = {
    "__init__.py": "aad62f93fa49197a4ef3bc09b3bf4ddc7ade66a08c7e9421cc5c51d083ccfa72",
    "adapter_info.py": "7a175e59c23b49af40f6521b6d2d98553861b709653a277bd0ae3a9f516f29e8",
    "mix.py": "bdd84f82f3752439d6f39ccd8c84fd18090f645c63c25a2719e514fe71725e0a",
    "mix_attention.py": "0f38c7e3ab19e5f37b75b6c1fb2e14bff64d6b750bfa37a1c47ce0b43266ea31",
    "mix_rules.py": "794de624a656212dc0973ea1bacd7d96df3995a0ca6ce9a178800f6d85f060a3",
    "simple.py": "52dc9732c1d99308566034c374e09edcb299c2421b98245dd6bede73fe9be7e9",
}

# Hugging Face 0ppxnhximxr/snapref-v3, snapref_v3.safetensors (BF16, 763,737,160 bytes).
ADAPTER = "snapref_v3.safetensors"
ADAPTER_SIZE = 763_737_160
ADAPTER_SHA256 = "bb386052eb97e8339c26711c05d297fbd5e7e555dedf29ab2f01542b62bbc655"
WEIGHTS_REPO = "0ppxnhximxr/snapref-v3"

MODES = ("cs", "char", "style")
MODE_LABELS = {
    "cs": "角色与画风",
    "char": "仅角色",
    "style": "仅画风",
}


def adapter_entry() -> tuple[str, str, int, str]:
    """Entry for gem_setup.prepare_asset: stored under models/loras so SnapRef can load it."""
    return ("loras", ADAPTER, ADAPTER_SIZE, ADAPTER_SHA256)


def remote_route(kind: str, name: str) -> str:
    """Relative Hugging Face path for each asset kind that gem_setup downloads."""
    if kind == "diffusion_models":
        return "zamay/Anima-Gem-2.9B/resolve/main/" + name
    if kind == "loras" and name == ADAPTER:
        return WEIGHTS_REPO + "/resolve/main/" + name
    return "circlestone-labs/Anima/resolve/main/split_files/" + kind + "/" + name


def snapref_plan(job: dict[str, Any]) -> dict[str, Any] | None:
    """Translate workbench fields into SnapRef (Advanced) arguments.

    Strength is the simple SnapRef node's linear per-picture weight (1 = as
    trained, 0 = off, 2 = twice). SnapRef (Advanced) takes those as weight_1 /
    weight_2 and keeps its own log-scale global strength at 0.0.

    Returns None when SnapRef is not active or every reference is disabled, in
    which case the caller generates a plain text-to-image image.
    """
    if job.get("ref_engine", "img2img") != "snapref":
        return None
    mode = job.get("snap_mode", "cs")
    if mode not in MODES:
        raise ValueError("未知的 SnapRef 参考模式：" + str(mode))
    fidelity = float(job.get("snap_fidelity", 1.0))
    if not math.isfinite(fidelity) or not 0.0 <= fidelity <= 1.0:
        raise ValueError("SnapRef Fidelity 需要在 0 到 1 之间")
    refs: list[tuple[str, float]] = []
    for path_key, weight_key in (
        ("reference", "snap_strength"),
        ("reference_2", "snap_strength_2"),
    ):
        path = job.get(path_key) or ""
        weight = float(job.get(weight_key, 1.0))
        if not math.isfinite(weight) or not 0.0 <= weight <= 2.0:
            raise ValueError("SnapRef 参考强度需要在 0 到 2 之间")
        if path and weight > 0.0:
            refs.append((str(path), weight))
    if not refs:
        return None
    two = bool(job.get("snap_two", False)) and mode != "style"
    if two and len(refs) > 2:
        raise ValueError("SnapRef 双人模式最多使用两张参考图")
    return {
        "mode": mode,
        "fidelity": fidelity,
        "two_characters": two,
        "refs": refs,
    }
