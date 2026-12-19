# SnapRef runtime (vendored)

- Source: <https://github.com/ArcAnima/SnapRef>
- Commit: `17f91ee098db14f203b81faa06d39c219fc8d312` (2026-12-16)
- Source directory: `comfyui_nodes/snapref/`
- Code license: Apache-2.0, see `LICENSE` in this directory.

The Python files are copied verbatim from that commit and loaded only inside the
Anima-Gem worker process. The ComfyUI browser extension (`web/snapref.js`) is not
needed by the workbench and is not vendored.

SnapRef v3 weights are a separate download from
<https://huggingface.co/0ppxnhximxr/snapref-v3> and are distributed under the
CircleStone Labs Non-Commercial License v1.2. They are downloaded by the
Anima-Gem installer to `sd-models/anima-gem/loras/snapref_v3.safetensors` and
verified against the published size and SHA-256.
