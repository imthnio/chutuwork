"""Translate aria2 and curl console output into model transfer snapshots."""

from __future__ import annotations

import re
import time
from pathlib import Path

# Published download sizes for disk preflight and remaining file estimates.
# The active transfer uses the length announced by the server/download client.
MODELS = [
    ("vae", "qwen_image_vae.safetensors", 253806246),
    ("text_encoder", "qwen3_vl_4b.safetensors", 8875719384),
    ("tokenizer_ready", "tokenizer.json", 7032403),
    ("tokenizer_ready", "tokenizer_config.json", 10868),
    ("dit_bf16", "krea2_raw_bf16.safetensors", 26283332608),
    ("dit_fp8", "krea2_raw_fp8_scaled.safetensors", 13141730784),
    ("turbo_bf16", "krea2_turbo_bf16.safetensors", 26283332608),
    ("turbo_fp8", "krea2_turbo_fp8_scaled.safetensors", 13141730784),
]


class ModelTransfer:
    def __init__(self, models: dict, both: bool, turbo: bool, *, fp8_only: bool = False):
        self.pending: dict[str, int] = {}
        for key, name, size in MODELS:
            if not turbo and key.startswith("turbo"):
                continue
            if not both and key.endswith("_bf16" if fp8_only else "_fp8"):
                continue
            if not (models[key] if key == "tokenizer_ready" else models[key]["exists"]):
                self.pending[name] = size
        self.part: Path | None = None
        self.curl = False
        self.total = self.offset = self.loaded = 0
        self.speed = 0.0
        self.sample = self.updated = 0.0

    def feed(self, line: str) -> bool:
        """Return True for progress-only lines that should stay out of logs."""
        if line.startswith("[跳过] 已就绪: "):
            self.pending.pop(line.split(": ", 1)[1], None)
        if line.startswith("[下载][") and " -> " in line:
            self.part = Path(line.rsplit(" -> ", 1)[1])
            # Remove earlier files even when several completed between polls.
            for _, name, _ in MODELS:
                if name == self.part.name.removesuffix(".part"):
                    break
                self.pending.pop(name, None)
            self.curl = False
            self.total = self.offset = self.loaded = 0
            self.speed = 0.0
            self.updated = self.sample = time.monotonic()
        if not self.part:
            return False
        resume = re.fullmatch(r"KREA_CURL (\d+)", line)
        if resume:
            self.curl = True
            self.loaded = self.offset = int(resume[1])
            self.total = 0
            self.speed = 0.0
            self.updated = self.sample = time.monotonic()
            return True
        if self.curl:
            length = re.search(r"KREA_LENGTH (\d+)", line)
            if length:
                self.total = self.offset + int(length[1])
                return True
            # curl writes sequentially. The meter rounds large numbers, so
            # read exact bytes from disk only in this fallback mode.
            if not re.match(r"\s*\d+\s+\S+\s+\d+\s+\S+\s+\d+\s+", line):
                return False
            try:
                loaded = self.part.stat().st_size
            except OSError:
                return True
            now = time.monotonic()
            elapsed = now - self.sample
            if elapsed >= 0.25 or loaded < self.loaded:
                rate = max(0, loaded - self.loaded) / max(0.25, elapsed)
                self.speed = rate if not self.speed or not rate else 0.65 * self.speed + 0.35 * rate
                self.loaded, self.sample = loaded, now
                if rate:
                    self.updated = now
            return True
        # Parallel aria2 parts may be sparse. Never count their apparent size.
        match = re.search(r"\[#[a-f0-9]+\s+(\d+)B/(\d+)B.*?DL:(\d+)B", line, re.IGNORECASE)
        if not match:
            return False
        loaded, self.total, speed = map(int, match.groups())
        if self.loaded != loaded:
            self.updated = time.monotonic()
        self.loaded, self.speed = loaded, speed
        return True

    def snapshot(self) -> dict | None:
        if not self.part:
            return None
        name = self.part.name.removesuffix(".part")
        speed = self.speed if time.monotonic() - self.updated < 5 else 0
        return {
            "name": name,
            "loaded": self.loaded,
            "total": self.total,
            "speed": round(speed),
            "later_bytes": sum(size for key, size in self.pending.items() if key != name),
        }
