#!/usr/bin/env bash
# ==============================================================================
# Krea 2 LoRA 训练环境 一键全自动检测与部署脚本 (Musubi-Tuner + 小白训练 WebUI)
# 适配: AutoDL / RunPod / Vast.ai / 阿里云 / 腾讯云 / 纯净 Ubuntu GPU 实例
# ==============================================================================
set -euo pipefail

# 若通过 curl | bash 运行，先自举拉取本仓库到 $HOME/krea2xunlian
BOOTSTRAP_DIR="${HOME}/krea2xunlian"
if [[ ! -f "$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd)/scripts/net_detect.sh" ]]; then
  echo "[引导] 检测到远程单文件执行，正在拉取完整 krea2xunlian 仓库..."
  if [[ -f /etc/network_turbo ]]; then source /etc/network_turbo || true; fi
  REPO_HTTPS="https://github.com/imthnio/krea2xunlian.git"
  if ! curl -fsSL --connect-timeout 3 "https://github.com" >/dev/null 2>&1; then
    for m in "https://ghfast.top/" "https://gh-proxy.com/" "https://mirror.ghproxy.com/" "https://ghproxy.net/" "https://gh.llkk.cc/" "https://ghproxy.cc/"; do
      if curl -fsSL --connect-timeout 3 "${m}${REPO_HTTPS}" >/dev/null 2>&1; then
        REPO_HTTPS="${m}${REPO_HTTPS}"
        break
      fi
    done
  fi
  rm -rf "$BOOTSTRAP_DIR"
  git clone --depth 1 "$REPO_HTTPS" "$BOOTSTRAP_DIR"
  exec bash "$BOOTSTRAP_DIR/install.sh" "$@"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WITH_MODELS=0
AUTO_START=0
for arg in "$@"; do
  case "$arg" in
    --with-models) WITH_MODELS=1 ;;
    --start) AUTO_START=1 ;;
  esac
done

echo "============================================================"
echo "   Krea 2 LoRA 一键全自动部署 (Musubi-Tuner + 小白 WebUI)"
echo "============================================================"

# ------------------------------------------------------------------------------
# 1. 自动检测实例硬件、系统、CUDA 驱动与最佳数据盘
# ------------------------------------------------------------------------------
echo "[1/6] 正在检测实例硬件与磁盘配置..."

OS_NAME=$(uname -s)
ARCH_NAME=$(uname -m)
CPU_CORES=$(nproc 2>/dev/null || echo "4")
RAM_GB=$(free -g 2>/dev/null | awk '/^Mem:/{print $2}' || echo "16")

GPU_NAME="Unknown GPU"
GPU_COUNT=0
VRAM_MB=0
DRIVER_VER="0"
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || echo "NVIDIA GPU")
  GPU_COUNT=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 || echo "0")
  DRIVER_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 | cut -d. -f1 || echo "0")
fi
VRAM_GB=$(( (VRAM_MB + 512) / 1024 ))

# 根据驱动版本自动选择 CUDA wheel 版本 (手册默认 cu128)
if [[ "${DRIVER_VER:-0}" -ge 570 ]]; then
  export CUDA_EXTRA="cu128"
elif [[ "${DRIVER_VER:-0}" -ge 550 ]]; then
  export CUDA_EXTRA="cu124"
else
  export CUDA_EXTRA="cu128"
fi

# 显存推荐精度
if [[ "${VRAM_MB:-0}" -ge 30000 ]]; then
  REC_PRECISION="bf16"
  REC_FP8="false"
  REC_SWAP=0
else
  REC_PRECISION="fp8"
  REC_FP8="true"
  REC_SWAP=12
fi

# 自动选择最大/数据盘存放模型与缓存
if [[ -d "/root/autodl-tmp" && -w "/root/autodl-tmp" ]]; then
  DATA_DIR="/root/autodl-tmp"
elif [[ -d "/workspace" && -w "/workspace" ]]; then
  DATA_DIR="/workspace"
elif [[ -d "/data" && -w "/data" ]]; then
  DATA_DIR="/data"
else
  DATA_DIR="$HOME"
fi

REPO_ROOT="${LORA_NEXT_ROOT:-${HOME}/lora-scripts-next}"
if [[ "$HOME" == "/root" ]]; then
  REPO_ROOT="/root/lora-scripts-next"
fi
MODELS_ROOT="$DATA_DIR/sd-models"
DISK_FREE_GB=$(df -BG "$DATA_DIR" 2>/dev/null | awk 'NR==2{gsub(/G/,"",$4); print $4}' || echo "0")

echo "  - 系统/架构 : $OS_NAME / $ARCH_NAME | CPU: ${CPU_CORES}核 | 内存: ${RAM_GB}GB"
echo "  - GPU 显卡  : ${GPU_NAME} x${GPU_COUNT} (${VRAM_GB}GB 显存, 驱动 ${DRIVER_VER})"
echo "  - CUDA 版本 : ${CUDA_EXTRA} | 推荐训练模式: ${REC_PRECISION} (省显存FP8=${REC_FP8})"
echo "  - 代码目录  : ${REPO_ROOT}"
echo "  - 模型数据盘: ${MODELS_ROOT} (可用空间 ${DISK_FREE_GB}GB)"

# ------------------------------------------------------------------------------
# 2. 安装基础系统工具 (git / curl / aria2) 并检测最快网络源
# ------------------------------------------------------------------------------
echo "[2/6] 正在检查基础工具与网络测速..."
if command -v apt-get >/dev/null 2>&1; then
  NEED_APT=()
  for pkg in git curl aria2 wget unzip; do
    command -v "$pkg" >/dev/null 2>&1 || NEED_APT+=("$pkg")
  done
  if [[ ${#NEED_APT[@]} -gt 0 ]]; then
    echo "  - 安装系统工具: ${NEED_APT[*]}"
    DEBIAN_FRONTEND=noninteractive apt-get update -qq || true
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${NEED_APT[@]}" || true
  fi
fi

# shellcheck disable=SC1091
source "$SCRIPT_DIR/scripts/net_detect.sh"
detect_best_network

# ------------------------------------------------------------------------------
# 3. 准备 Conda 环境
# ------------------------------------------------------------------------------
echo "[3/6] 正在准备 Conda 环境..."
CONDA_SH=""
for c in "/root/miniconda3/etc/profile.d/conda.sh" "/opt/conda/etc/profile.d/conda.sh" "${HOME}/miniconda3/etc/profile.d/conda.sh" "${HOME}/anaconda3/etc/profile.d/conda.sh"; do
  if [[ -f "$c" ]]; then
    CONDA_SH="$c"
    break
  fi
done

if [[ -z "$CONDA_SH" ]]; then
  echo "  - 未检测到 Conda，正在自动极速安装 Miniconda3..."
  MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-${ARCH_NAME}.sh"
  if [[ "${NET_REGION:-global}" == "cn" ]]; then
    MINICONDA_URL="https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-${ARCH_NAME}.sh"
  fi
  curl -fSL "$MINICONDA_URL" -o /tmp/miniconda.sh
  bash /tmp/miniconda.sh -b -p "${HOME}/miniconda3"
  rm -f /tmp/miniconda.sh
  CONDA_SH="${HOME}/miniconda3/etc/profile.d/conda.sh"
fi

# shellcheck disable=SC1090
source "$CONDA_SH"
echo "  - Conda 已就绪: $(command -v conda)"

# ------------------------------------------------------------------------------
# 4. 克隆 lora-scripts-next 并配置双 Python 环境 (按部署手册)
# ------------------------------------------------------------------------------
echo "[4/6] 正在拉取主项目 lora-scripts-next 与 musubi-tuner..."
if [[ ! -d "$REPO_ROOT/.git" ]]; then
  fast_git_clone "https://github.com/wochenlong/lora-scripts-next.git" "$REPO_ROOT"
else
  echo "  - 已存在 $REPO_ROOT，跳过克隆"
fi

cd "$REPO_ROOT"

# 写入加速源配置到 lora-scripts-next
mkdir -p "$REPO_ROOT/config"
cat > "$REPO_ROOT/config/download-sources.local.json" <<EOF
{
  "pip_index_url": "${PIP_INDEX_URL}",
  "pytorch_index_url": "${PYTORCH_INDEX_URL}",
  "hf_endpoint": "${HF_ENDPOINT}",
  "github_url_prefix": "${GH_PREFIX}"
}
EOF

# 写入硬件自动检测报告，供小白 WebUI 读取
cat > "$REPO_ROOT/config/krea2_hardware.json" <<EOF
{
  "gpu_name": "${GPU_NAME}",
  "gpu_count": ${GPU_COUNT},
  "vram_mb": ${VRAM_MB},
  "vram_gb": ${VRAM_GB},
  "driver_major": ${DRIVER_VER},
  "cuda_extra": "${CUDA_EXTRA}",
  "recommended_precision": "${REC_PRECISION}",
  "recommended_fp8": ${REC_FP8},
  "recommended_blocks_to_swap": ${REC_SWAP},
  "data_dir": "${DATA_DIR}",
  "models_dir": "${REPO_ROOT}/sd-models/krea2",
  "disk_free_gb": ${DISK_FREE_GB},
  "net_region": "${NET_REGION:-global}",
  "model_hub": "${MODEL_HUB:-huggingface}"
}
EOF

# 挂载/软链接模型目录到数据盘
mkdir -p "$MODELS_ROOT/krea2"
if [[ "$MODELS_ROOT" != "$REPO_ROOT/sd-models" ]]; then
  if [[ -d "$REPO_ROOT/sd-models" && ! -L "$REPO_ROOT/sd-models" ]]; then
    cp -rn "$REPO_ROOT/sd-models/"* "$MODELS_ROOT/" 2>/dev/null || true
    rm -rf "$REPO_ROOT/sd-models"
  fi
  ln -sfn "$MODELS_ROOT" "$REPO_ROOT/sd-models"
fi

echo "[5/6] 正在配置双 Python 环境 (lora-next + musubi_tuner/.venv)..."
# 5.1 WebUI 环境: lora-next (Python 3.11)
if ! conda env list | awk '{print $1}' | grep -qx "lora-next"; then
  conda create -n lora-next python=3.11 -y
fi
conda activate lora-next

pip install -U pip uv -i "$PIP_INDEX_URL"
uv pip install --python "$(which python)" torch==2.8.0 torchvision torchaudio \
  --index-url "$PYTORCH_INDEX_URL" \
  --extra-index-url "https://download.pytorch.org/whl/${CUDA_EXTRA}" \
  --extra-index-url "$PIP_INDEX_URL"
uv pip install --python "$(which python)" -r "$REPO_ROOT/requirements.txt" --index-url "$PIP_INDEX_URL"

# 5.2 Musubi 训练环境: extensions/musubi_tuner/.venv
MUSUBI_DIR="$REPO_ROOT/extensions/musubi_tuner"
MUSUBI_COMMIT="e0cbd8f3dfe38365b10f8bc790b980f8894e8ba1"
mkdir -p "$REPO_ROOT/extensions"
if [[ ! -d "$MUSUBI_DIR/.git" && ! -f "$MUSUBI_DIR/pyproject.toml" ]]; then
  fast_git_clone "https://github.com/kohya-ss/musubi-tuner.git" "$MUSUBI_DIR"
  git -C "$MUSUBI_DIR" checkout "$MUSUBI_COMMIT" || echo "  - 提示: 保留 musubi-tuner 当前分支"
fi

cd "$MUSUBI_DIR"
if [[ ! -d ".venv" ]]; then
  uv venv .venv --python 3.11
fi

MUSUBI_PY="$MUSUBI_DIR/.venv/bin/python"
if ! uv pip install --python "$MUSUBI_PY" torch==2.11.0 torchvision torchaudio \
  --index-url "$PYTORCH_INDEX_URL" \
  --extra-index-url "https://download.pytorch.org/whl/${CUDA_EXTRA}" \
  --extra-index-url "$PIP_INDEX_URL"; then
  echo "  - 回退安装兼容当前 CUDA 的最新 PyTorch..."
  uv pip install --python "$MUSUBI_PY" torch torchvision torchaudio \
    --index-url "$PYTORCH_INDEX_URL" \
    --extra-index-url "https://download.pytorch.org/whl/${CUDA_EXTRA}" \
    --extra-index-url "$PIP_INDEX_URL"
fi

uv pip install --python "$MUSUBI_PY" -e "$MUSUBI_DIR" tensorboard bitsandbytes safetensors toml accelerate \
  --index-url "$PIP_INDEX_URL"

# ------------------------------------------------------------------------------
# 6. 安装小白训练 WebUI 与一键启动脚本
# ------------------------------------------------------------------------------
echo "[6/6] 正在安装小白训练 WebUI 与启动脚本..."
mkdir -p "$REPO_ROOT/krea2_easy_ui" "$REPO_ROOT/krea2_easy_scripts"
cp -r "$SCRIPT_DIR/webui/"* "$REPO_ROOT/krea2_easy_ui/"
cp -r "$SCRIPT_DIR/scripts/"* "$REPO_ROOT/krea2_easy_scripts/"
chmod +x "$REPO_ROOT/krea2_easy_scripts/"*.sh

START_SCRIPT="${HOME}/start_lora_next.sh"
cp "$SCRIPT_DIR/start.sh" "$START_SCRIPT"
chmod +x "$START_SCRIPT"
cp "$SCRIPT_DIR/start.sh" "$REPO_ROOT/start_krea2_easy.sh"
chmod +x "$REPO_ROOT/start_krea2_easy.sh"

if [[ "$WITH_MODELS" == "1" ]]; then
  export KREA2_MODELS_DIR="$MODELS_ROOT/krea2"
  bash "$REPO_ROOT/krea2_easy_scripts/download_models.sh" auto 0
fi

echo ""
echo "============================================================"
echo " ✅ Krea 2 LoRA 训练环境全部部署完成！"
echo "============================================================"
echo " 1. 启动命令: bash $START_SCRIPT"
echo " 2. 小白训练界面: 浏览器打开实例 6006 端口 (AutoDL 点击【自定义服务】)"
echo " 3. 模型存放目录: $MODELS_ROOT/krea2 (可在 WebUI 内一键极速下载)"
echo "============================================================"

if [[ "$AUTO_START" == "1" ]]; then
  exec bash "$START_SCRIPT"
fi
