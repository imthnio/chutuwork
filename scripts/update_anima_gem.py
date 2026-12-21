"""Sync stable Anima-Gem checkpoints. Run with python -m scripts.update_anima_gem."""

import hashlib
import json
import math
import re
from pathlib import Path
from urllib.request import Request, urlopen

from webui.gem_setup import FILES

ROOT = Path(__file__).resolve().parents[1]
REPO = "zamay/Anima-Gem-2.9B"
PATTERN = re.compile(r"Anima-Gem-2\.9B-v([0-9]+(?:\.[0-9]+)*)\.safetensors")
# SHA-256 of the sorted {tensor name: [dtype, shape]} mapping of v3.
SCHEMA = "c6c6f191689b9987a85fe615c15504277bb61ba357bb38cdbec1b06ff238f647"
LIMIT = 256 * 1024


def version(name):
    match = PATTERN.fullmatch(name)
    if not match:
        raise ValueError(f"Unexpected checkpoint name: {name}")
    return tuple(map(int, match[1].split(".")))


def latest(files):
    candidates = [f for f in files if PATTERN.fullmatch(f["rfilename"])]
    item = max(candidates, key=lambda f: version(f["rfilename"]))
    lfs = item["lfs"]
    size, digest = item["size"], lfs["sha256"]
    if (
        type(size) is not int
        or size != lfs["size"]
        or not re.fullmatch("[0-9a-f]{64}", digest)
    ):
        raise ValueError("Invalid LFS metadata")
    return item["rfilename"], size, digest


def verify_header(data, size):
    length = int.from_bytes(data[:8], "little")
    if not 0 < length <= len(data) - 8:
        raise ValueError("Incomplete safetensors header")
    tensors = json.loads(data[8 : 8 + length])
    tensors.pop("__metadata__", None)
    schema = {k: [v["dtype"], v["shape"]] for k, v in tensors.items()}
    if (
        hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()
        != SCHEMA
    ):
        raise ValueError(
            "Anima-Gem tensor layout changed, review compatibility before updating"
        )
    end = 0
    for tensor in sorted(tensors.values(), key=lambda t: t["data_offsets"]):
        start, stop = tensor["data_offsets"]
        if start != end or stop - start != 2 * math.prod(tensor["shape"]):
            raise ValueError("Invalid BF16 tensor offsets")
        end = stop
    if 8 + length + end != size:
        raise ValueError("File size does not match tensor data")


def update(root, current, release):
    old, old_size, old_sha = current
    name, size, sha = release
    if version(name) <= version(old):
        if current != release:
            raise ValueError("Upstream version regressed or the pinned file changed")
        return False

    before = Path(old).stem.rsplit("-", 1)[1]
    after = Path(name).stem.rsplit("-", 1)[1]
    label = "Anima-Gem 2.9B · "
    changes = {
        "webui/gem_setup.py": [(old, name), (str(old_size), str(size)), (old_sha, sha)],
        "webui/gem_workflow.json": [
            (old, name),
            (label + before, label + after),
            ("Anima-Gem/Anima-Gem-" + before, "Anima-Gem/Anima-Gem-" + after),
        ],
        "webui/index.html": [(label + before, label + after)],
        "README.md": [
            (old, name),
            (
                "## 可选安装 Anima-Gem 2.9B " + before,
                "## 可选安装 Anima-Gem 2.9B " + after,
            ),
        ],
    }
    pending = {}
    for file, pairs in changes.items():
        path = root / file
        text = path.read_text(encoding="utf-8")
        for src, dst in pairs:
            if src not in text:
                raise ValueError(f"Cannot find {src} in {file}")
            text = text.replace(src, dst)
        pending[path] = text
    for path, text in pending.items():
        path.write_text(text, encoding="utf-8")
    return True


def main():
    with urlopen(
        f"https://huggingface.co/api/models/{REPO}?blobs=true", timeout=30
    ) as response:
        info = json.load(response)
    revision = info["sha"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Invalid model revision")
    release = latest(info["siblings"])
    name, size, digest = release
    url = f"https://huggingface.co/{REPO}/resolve/{revision}/{name}"
    with urlopen(
        Request(url, headers={"Range": f"bytes=0-{LIMIT - 1}"}), timeout=45
    ) as response:
        verify_header(response.read(LIMIT), size)
    changed = update(ROOT, FILES[0][1:], release)
    print("Updated" if changed else "Already current", name, size, digest, revision)


if __name__ == "__main__":
    main()
