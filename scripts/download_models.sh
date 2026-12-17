#!/usr/bin/env bash
# ==============================================================================
# Krea 2 模型极速多线程下载脚本 (aria2c 16线程 + ModelScope/HuggingFace 自动切换)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/net_detect.sh"

MODELS_DIR="${KREA2_MODELS_DIR:-/root/lora-scripts-next/sd-models/krea2}"
VARIANT="${1:-auto}"      # auto | bf16 | fp8 | both
INCLUDE_TURBO="${2:-0}"   # 0 | 1

if [[ -z "${MODEL_HUB:-}" ]]; then
  detect_best_network
fi

mkdir -p "$MODELS_DIR/qwen3-vl-tokenizer"

# 自动根据显存选择底模精度
if [[ "$VARIANT" == "auto" ]]; then
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 || echo "24576")
  if [[ "${VRAM_MB:-0}" -ge 30000 ]]; then
    VARIANT="bf16"
    echo "[模型] 检测到显存 ${VRAM_MB} MB (>=30GB)，自动选择高画质底模: krea2_raw_bf16.safetensors"
  else
    VARIANT="fp8"
    echo "[模型] 检测到显存 ${VRAM_MB} MB (<30GB)，自动选择省显存底模: krea2_raw_fp8_scaled.safetensors"
  fi
fi

# 生成 ModelScope 或 HuggingFace 下载 URL
hub_file_url() {
  local repo="$1"
  local filepath="$2"
  if [[ "${MODEL_HUB:-modelscope}" == "modelscope" ]]; then
    echo "https://modelscope.cn/models/${repo}/resolve/master/${filepath}"
  elif [[ "${MODEL_HUB:-huggingface}" == "huggingface" ]]; then
    echo "https://huggingface.co/${repo}/resolve/main/${filepath}"
  else
    echo "https://hf-mirror.com/${repo}/resolve/main/${filepath}"
  fi
}

# 16线程极速断点续传下载
fast_download() {
  local repo="$1"
  local remote_path="$2"
  local local_path="$3"
  local min_bytes="${4:-1024}"

  if [[ -f "$local_path" ]]; then
    local cur_size
    cur_size=$(stat -c%s "$local_path" 2>/dev/null || stat -f%z "$local_path" 2>/dev/null || echo "0")
    if [[ "$cur_size" -ge "$min_bytes" && ! -f "${local_path}.aria2" ]]; then
      echo "[跳过] 已存在: $(basename "$local_path") ($(numfmt --to=iec "$cur_size" 2>/dev/null || echo "${cur_size}B"))"
      return 0
    fi
  fi

  local url
  url=$(hub_file_url "$repo" "$remote_path")
  echo "[下载] $url -> $local_path"

  if command -v aria2c >/dev/null 2>&1; then
    if aria2c -c -x 16 -s 16 -k 1M --file-allocation=none --console-log-level=warn --summary-interval=5 \
      -d "$(dirname "$local_path")" -o "$(basename "$local_path")" "$url"; then
      return 0
    fi
  fi

  echo "[回退] 使用 curl 断点续传下载..."
  curl -fSL -C - --retry 5 --retry-delay 3 -o "$local_path" "$url"
}

echo "============================================================"
echo " 开始下载 Krea 2 训练所需模型到: $MODELS_DIR"
echo " 下载源: ${MODEL_HUB} | 精度模式: ${VARIANT}"
echo "============================================================"

# 1. VAE (必选, ~254MB)
fast_download "Comfy-Org/Krea-2" "vae/qwen_image_vae.safetensors" "$MODELS_DIR/qwen_image_vae.safetensors" 100000000

# 2. 文本编码器 Qwen3-VL-4B (必选, ~8.8GB)
fast_download "Comfy-Org/Krea-2" "text_encoders/qwen3vl_4b_bf16.safetensors" "$MODELS_DIR/qwen3_vl_4b.safetensors" 1000000000

# 3. 分词器目录 qwen3-vl-tokenizer/ (必选)
for tok_file in tokenizer.json tokenizer_config.json chat_template.json vocab.json merges.txt config.json; do
  fast_download "Qwen/Qwen3-VL-4B-Instruct" "$tok_file" "$MODELS_DIR/qwen3-vl-tokenizer/$tok_file" 100
done

# 4. 训练主底模
if [[ "$VARIANT" == "bf16" || "$VARIANT" == "both" ]]; then
  fast_download "Comfy-Org/Krea-2" "diffusion_models/krea2_raw_bf16.safetensors" "$MODELS_DIR/krea2_raw_bf16.safetensors" 10000000000
fi
if [[ "$VARIANT" == "fp8" || "$VARIANT" == "both" ]]; then
  fast_download "Comfy-Org/Krea-2" "diffusion_models/krea2_raw_fp8_scaled.safetensors" "$MODELS_DIR/krea2_raw_fp8_scaled.safetensors" 5000000000
fi

# 5. 可选 Turbo 采样底模
if [[ "$INCLUDE_TURBO" == "1" ]]; then
  if [[ "$VARIANT" == "bf16" || "$VARIANT" == "both" ]]; then
    fast_download "Comfy-Org/Krea-2" "diffusion_models/krea2_turbo_bf16.safetensors" "$MODELS_DIR/krea2_turbo_bf16.safetensors" 10000000000
  else
    fast_download "Comfy-Org/Krea-2" "diffusion_models/krea2_turbo_fp8_scaled.safetensors" "$MODELS_DIR/krea2_turbo_fp8_scaled.safetensors" 5000000000
  fi
fi

echo "============================================================"
echo " Krea 2 模型下载完成！"
ls -lh "$MODELS_DIR"
echo "============================================================"
