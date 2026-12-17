#!/usr/bin/env bash
# ==============================================================================
# Krea 2 模型极速多线程下载脚本 (aria2c 16线程 + ModelScope/HuggingFace 自动切换与回退)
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
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || echo "")
  VRAM_MB="${VRAM_MB:-24576}"
  if [[ "$VRAM_MB" -ge 30000 ]]; then
    VARIANT="bf16"
    echo "[模型] 检测到显存 ${VRAM_MB} MB (>=30GB)，自动选择高画质底模: krea2_raw_bf16.safetensors"
  else
    VARIANT="fp8"
    echo "[模型] 检测到显存 ${VRAM_MB} MB (<30GB)，自动选择省显存底模: krea2_raw_fp8_scaled.safetensors"
  fi
fi

# 获取文件字节数（兼容 Linux/macOS，跟随软链接）
_file_size() {
  local p="$1"
  stat -Lc%s "$p" 2>/dev/null || stat -Lf%z "$p" 2>/dev/null || echo "0"
}

# 优先检测并零拷贝软链接 AutoDL 公共模型库中的 Krea 2 模型（不占系统盘/数据盘空间）
_link_autodl_models() {
  local autodl_krea="/.autodl-model/data/krea"
  [[ -d "$autodl_krea" ]] || return 0

  local linked=0
  _try_link() {
    local src="$1"
    local dst="$2"
    local min_b="${3:-1024}"
    if [[ -f "$src" && ! -e "$dst" ]]; then
      local sz
      sz=$(_file_size "$src")
      if [[ "$sz" -ge "$min_b" ]]; then
        ln -sfn "$src" "$dst"
        echo "[复用] 已秒级软链接 AutoDL 公共模型: $(basename "$dst")"
        linked=$((linked + 1))
      fi
    fi
  }

  local raw_dir="$autodl_krea/Krea-2-Raw"
  local turbo_dir="$autodl_krea/Krea-2-Turbo"
  if [[ -d "$raw_dir" ]]; then
    _try_link "$raw_dir/raw.safetensors" "$MODELS_DIR/krea2_raw_bf16.safetensors" 10000000000
    _try_link "$raw_dir/text_encoder/model.safetensors" "$MODELS_DIR/qwen3_vl_4b.safetensors" 1000000000
    _try_link "$raw_dir/vae/diffusion_pytorch_model.safetensors" "$MODELS_DIR/qwen_image_vae.safetensors" 100000000
    if [[ -d "$raw_dir/tokenizer" ]]; then
      for tf in "$raw_dir/tokenizer/"*; do
        [[ -f "$tf" ]] && _try_link "$tf" "$MODELS_DIR/qwen3-vl-tokenizer/$(basename "$tf")" 10
      done
    fi
  fi
  if [[ -d "$turbo_dir" ]]; then
    _try_link "$turbo_dir/turbo.safetensors" "$MODELS_DIR/krea2_turbo_bf16.safetensors" 10000000000
  fi
  if [[ "$linked" -gt 0 ]]; then
    echo "[模型] 已从 AutoDL 公共模型库零拷贝链接 ${linked} 个文件（0 字节本地占用）"
  fi
}

# 生成指定下载源的 URL
hub_file_url_for() {
  local hub="$1"
  local repo="$2"
  local filepath="$3"
  case "$hub" in
    modelscope)
      echo "https://modelscope.cn/models/${repo}/resolve/master/${filepath}"
      ;;
    huggingface)
      echo "https://huggingface.co/${repo}/resolve/main/${filepath}"
      ;;
    *)
      echo "https://hf-mirror.com/${repo}/resolve/main/${filepath}"
      ;;
  esac
}

# 构建按优先级排序的源列表（当前首选源失败时自动切换备用源）
_hub_candidates() {
  case "${MODEL_HUB:-modelscope}" in
    huggingface) echo "huggingface hf-mirror modelscope" ;;
    hf-mirror)   echo "hf-mirror modelscope huggingface" ;;
    *)           echo "modelscope hf-mirror huggingface" ;;
  esac
}

# 16线程极速断点续传下载（支持多源自动回退 + 下载完整性校验）
fast_download() {
  local repo="$1"
  local remote_path="$2"
  local local_path="$3"
  local min_bytes="${4:-1024}"
  local optional="${5:-0}"

  if [[ -f "$local_path" ]]; then
    local cur_size
    cur_size=$(_file_size "$local_path")
    if [[ "$cur_size" -ge "$min_bytes" && ! -f "${local_path}.aria2" ]]; then
      echo "[跳过] 已存在: $(basename "$local_path") ($(numfmt --to=iec "$cur_size" 2>/dev/null || echo "${cur_size}B"))"
      return 0
    fi
  fi

  local hub url cur_size
  local is_large=0
  [[ "$min_bytes" -ge 1048576 ]] && is_large=1

  for hub in $(_hub_candidates); do
    url=$(hub_file_url_for "$hub" "$repo" "$remote_path")
    echo "[下载][$hub] $url -> $local_path"

    # 大文件使用 aria2c 16线程满速下载 + 禁用故障IPv6 + 低速(<100KB/s)自动熔断切源
    if [[ "$is_large" == "1" ]] && command -v aria2c >/dev/null 2>&1; then
      if aria2c -c -x 16 -s 16 -k 1M --max-connection-per-server=16 \
        --disable-ipv6=true --connect-timeout=15 --timeout=45 \
        --lowest-speed-limit=100K --max-tries=2 --retry-wait=2 \
        --file-allocation=none --auto-file-renaming=false --allow-overwrite=true \
        --console-log-level=warn --summary-interval=5 \
        -d "$(dirname "$local_path")" -o "$(basename "$local_path")" "$url"; then
        cur_size=$(_file_size "$local_path")
        if [[ "$cur_size" -ge "$min_bytes" && ! -f "${local_path}.aria2" ]]; then
          return 0
        fi
        echo "[警告] aria2c 下载文件大小不足 (${cur_size} < ${min_bytes})，尝试回退..."
      else
        echo "[提示] aria2c 从 $hub 下载失败或过慢，尝试回退/切换高速源..."
      fi
    fi

    # 小文件直接走 curl，或大文件回退 curl（带低速熔断）
    # 注意：aria2c 16线程分片留下的稀疏临时文件不可被 curl -C - 续传，需先清理
    local curl_speed_args=()
    if [[ "$is_large" == "1" ]]; then
      if [[ -f "${local_path}.aria2" ]]; then
        rm -f "$local_path" "${local_path}.aria2"
      fi
      echo "[回退][$hub] 使用 curl 断点续传下载..."
      curl_speed_args=(--speed-limit 102400 --speed-time 15)
    fi
    if curl -4 -fSL -C - --connect-timeout 15 --retry 2 --retry-delay 2 "${curl_speed_args[@]}" -o "$local_path" "$url"; then
      cur_size=$(_file_size "$local_path")
      if [[ "$cur_size" -ge "$min_bytes" ]]; then
        rm -f "${local_path}.aria2"
        return 0
      fi
      echo "[警告] curl 下载文件过小 (${cur_size} < ${min_bytes})，清理并切换下一源..."
      rm -f "$local_path" "${local_path}.aria2"
    else
      # 防止损坏的小文件残留影响下一源
      if [[ -f "$local_path" && $(_file_size "$local_path") -lt "$min_bytes" && ! -f "${local_path}.aria2" ]]; then
        rm -f "$local_path"
      fi
    fi
  done

  if [[ "$optional" == "1" ]]; then
    echo "[提示] 可选文件未找到，已跳过: $remote_path"
    return 0
  fi

  echo "[错误] 所有下载源均失败: $remote_path" >&2
  return 1
}

echo "============================================================"
echo " 开始下载 Krea 2 训练所需模型到: $MODELS_DIR"
echo " 首选下载源: ${MODEL_HUB} | 精度模式: ${VARIANT}"
echo "============================================================"

_link_autodl_models

# 1. VAE (必选, ~254MB)
fast_download "Comfy-Org/Krea-2" "vae/qwen_image_vae.safetensors" "$MODELS_DIR/qwen_image_vae.safetensors" 100000000

# 2. 文本编码器 Qwen3-VL-4B (必选, ~8.8GB)
fast_download "Comfy-Org/Krea-2" "text_encoders/qwen3vl_4b_bf16.safetensors" "$MODELS_DIR/qwen3_vl_4b.safetensors" 1000000000

# 3. 分词器目录 qwen3-vl-tokenizer/ (必选)
for tok_file in tokenizer.json tokenizer_config.json chat_template.json vocab.json merges.txt config.json; do
  fast_download "Qwen/Qwen3-VL-4B-Instruct" "$tok_file" "$MODELS_DIR/qwen3-vl-tokenizer/$tok_file" 100
done
# 可选模板文件（部分版本依赖 chat_template.jinja）
fast_download "Qwen/Qwen3-VL-4B-Instruct" "chat_template.jinja" "$MODELS_DIR/qwen3-vl-tokenizer/chat_template.jinja" 50 1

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
  fi
  if [[ "$VARIANT" == "fp8" || "$VARIANT" == "both" ]]; then
    fast_download "Comfy-Org/Krea-2" "diffusion_models/krea2_turbo_fp8_scaled.safetensors" "$MODELS_DIR/krea2_turbo_fp8_scaled.safetensors" 5000000000
  fi
fi

echo "============================================================"
echo " ✅ Krea 2 模型下载完成！"
ls -lh "$MODELS_DIR"
echo "============================================================"
