#!/usr/bin/env bash
# ==============================================================================
# Krea 2 模型极速多线程下载脚本 (aria2c 16线程 + ModelScope/HuggingFace 自动切换与回退)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/net_detect.sh"

MODELS_DIR="${KREA2_MODELS_DIR:-${LORA_NEXT_ROOT:-$HOME/lora-scripts-next}/sd-models/krea2}"
CHECKER="$SCRIPT_DIR/../krea2_easy_ui/check_files.py"
[[ -f "$CHECKER" ]] || CHECKER="$SCRIPT_DIR/../webui/check_files.py"
[[ -f "$CHECKER" ]] || { echo "[错误] 文件检查模块缺失，请更新安装脚本" >&2; exit 1; }
PYTHON="${KREA2_PYTHON:-python3}"
VARIANT="${1:-auto}"      # auto | bf16 | fp8 | both
INCLUDE_TURBO="${2:-0}"   # 0 | 1

case "$VARIANT" in
  auto) VARIANT=bf16 ;; # Musubi 从 BF16 底模动态量化，不能直接训练预量化文件
  bf16|fp8|both) ;;
  *) echo "[错误] 精度必须是 auto、bf16、fp8 或 both" >&2; exit 2 ;;
esac
[[ "$INCLUDE_TURBO" =~ ^[01]$ ]] || { echo "[错误] Turbo 参数必须为 0 或 1" >&2; exit 2; }
mkdir -p "$MODELS_DIR/qwen3-vl-tokenizer"
if command -v flock >/dev/null 2>&1; then
  exec 9>"$MODELS_DIR/.krea2-download.lock"
  flock -n 9 || { echo "[错误] 此目录正在下载模型" >&2; exit 1; }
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

  local hub url part name
  name=$(basename "$local_path")
  part="${local_path}.part"
  if "$PYTHON" "$CHECKER" "$local_path" "$min_bytes" "$name"; then
    echo "[跳过] 已就绪: $name"
    return 0
  fi
  if [[ -L "$local_path" || -L "$part" ]]; then
    echo "[错误] 共享模型链接异常，请检查挂载：$local_path" >&2
    return 1
  fi

  if [[ -z "${MODEL_HUB:-}" ]]; then detect_best_network; fi
  local available
  available=$(df -Pk "$MODELS_DIR" | awk 'END {print $4}')
  if (( available * 1024 < min_bytes - $(_file_size "$part") )); then
    echo "[错误] 剩余空间不足以下载 $name，请扩容或更换模型目录。" >&2
    return 1
  fi
  for hub in $(_hub_candidates); do
    url=$(hub_file_url_for "$hub" "$repo" "$remote_path")
    echo "[下载][$hub] $url -> $part"
    local success=0
    if (( min_bytes >= 1048576 )) && command -v aria2c >/dev/null 2>&1; then
      if aria2c -c -x 16 -s 16 -k 1M --max-connection-per-server=16 \
        --disable-ipv6=true --connect-timeout=15 --timeout=45 \
        --lowest-speed-limit=100K --max-tries=2 --retry-wait=2 \
        --file-allocation=none --auto-file-renaming=false --allow-overwrite=true \
        --console-log-level=warn --summary-interval=0 --human-readable=false \
        --show-console-readout=true --truncate-console-readout=false \
        -d "$(dirname "$part")" -o "$(basename "$part")" "$url"; then
        success=1
      fi
    fi
    if (( ! success )); then
      # 多线程留下的稀疏文件不能让 curl 顺序续传。
      if [[ -f "${part}.aria2" ]]; then rm -f -- "$part" "${part}.aria2"; fi
      echo "KREA_CURL $(_file_size "$part")"
      # 只输出文件长度，不把重定向中的临时下载地址写入日志。
      local status="" length="" header
      if curl -4 -fSL -D - -C - --connect-timeout 15 --max-time 14400 --speed-limit 102400 \
        --speed-time 20 --retry 2 --retry-delay 2 -o "$part" "$url" |
        while IFS= read -r header; do
          header=${header%$'\r'}
          case "$header" in
            HTTP/*) length=""; status=${header#* }; status=${status%% *} ;;
            [Cc]ontent-[Ll]ength:*) length=${header#*:} ;;
            "") if [[ "$status" =~ ^20[06]$ && "$length" =~ ^[[:space:]]*([0-9]+)$ ]]; then
                  printf '\nKREA_LENGTH %s\n' "${BASH_REMATCH[1]}"
                fi ;;
          esac
        done; then
        success=1
      fi
    fi
    if (( success )); then
      if "$PYTHON" "$CHECKER" "$part" "$min_bytes" "$name"; then
        mv -f -- "$part" "$local_path"
        rm -f -- "${local_path}.aria2"
        return 0
      fi
      echo "[警告] 文件结构或大小不符，切换下一下载源..."
      rm -f -- "$part" "${part}.aria2"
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
echo " 首选下载源: ${MODEL_HUB:-按需测速} | 精度模式: ${VARIANT}"
echo "============================================================"

_link_autodl_models

# 1. VAE (必选, ~254MB)
fast_download "Comfy-Org/Krea-2" "vae/qwen_image_vae.safetensors" "$MODELS_DIR/qwen_image_vae.safetensors" 100000000

# 2. 文本编码器 Qwen3-VL-4B (必选, ~8.8GB)
fast_download "Comfy-Org/Krea-2" "text_encoders/qwen3vl_4b_bf16.safetensors" "$MODELS_DIR/qwen3_vl_4b.safetensors" 1000000000

# 3. 分词器目录 qwen3-vl-tokenizer/ (必选)
for tok_file in tokenizer.json tokenizer_config.json; do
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
  fi
  if [[ "$VARIANT" == "fp8" || "$VARIANT" == "both" ]]; then
    fast_download "Comfy-Org/Krea-2" "diffusion_models/krea2_turbo_fp8_scaled.safetensors" "$MODELS_DIR/krea2_turbo_fp8_scaled.safetensors" 5000000000
  fi
fi

echo "============================================================"
echo " ✅ Krea 2 模型下载完成！"
ls -lh "$MODELS_DIR"
echo "============================================================"
