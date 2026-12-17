#!/usr/bin/env bash
# ==============================================================================
# Krea 2 LoRA 一键启动脚本
# - 6006 端口 (EASY_UI_PORT): 小白一键训练界面 (AutoDL/算家云自定义服务默认端口)
# - 6007 端口 (PRO_UI_PORT) : Next Trainer 专业版 WebUI
# - 6008 端口 (TRAIN_MONITOR_PORT): Train Monitor 训练监控服务
# ==============================================================================
set -euo pipefail

REPO_ROOT="${LORA_NEXT_ROOT:-${HOME}/lora-scripts-next}"
if [[ ! -d "$REPO_ROOT" && -d "/root/lora-scripts-next" ]]; then
  REPO_ROOT="/root/lora-scripts-next"
fi

if [[ ! -f "$REPO_ROOT/krea2_easy_ui/app.py" ]]; then
  echo "[错误] 未找到小白训练界面 ($REPO_ROOT/krea2_easy_ui/app.py)，请先运行安装脚本。" >&2
  exit 1
fi

LOG_DIR="${HOME}/.lora-next/logs"
mkdir -p "$LOG_DIR" "$REPO_ROOT/config/autosave" "$REPO_ROOT/logs" "$REPO_ROOT/output"

CONDA_SH=""
for c in \
  "/root/miniconda3/etc/profile.d/conda.sh" \
  "/opt/conda/etc/profile.d/conda.sh" \
  "/opt/miniconda3/etc/profile.d/conda.sh" \
  "${HOME}/miniconda3/etc/profile.d/conda.sh" \
  "${HOME}/anaconda3/etc/profile.d/conda.sh"; do
  if [[ -f "$c" ]]; then
    CONDA_SH="$c"
    break
  fi
done

if [[ -z "$CONDA_SH" ]]; then
  echo "[错误] 未检测到 Conda，请先运行 install.sh 完成部署。" >&2
  exit 1
fi

# Conda 激活钩子可能引用未定义变量，临时关闭 set -u
set +u
# shellcheck disable=SC1090
source "$CONDA_SH"
conda activate lora-next
set -u

if [[ -f /etc/network_turbo ]]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo || true
fi

cd "$REPO_ROOT"
export KREA2_FALLBACK=0
if [[ -z "${EASY_UI_PORT:-}${PRO_UI_PORT:-}${TRAIN_MONITOR_PORT:-}" ]]; then
  export KREA2_FALLBACK=1
fi
EASY_PORT="${EASY_UI_PORT:-6006}"
PRO_PORT="${PRO_UI_PORT:-6007}"
MONITOR_PORT="${TRAIN_MONITOR_PORT:-6008}"

export OMP_NUM_THREADS=1
export HF_HOME="${REPO_ROOT}/huggingface"
export PYTHONUTF8=1
if [[ -z "${HF_ENDPOINT:-}" && -f "$REPO_ROOT/config/download-sources.local.json" ]]; then
  DETECTED_HF_EP=$(sed -n 's/.*"hf_endpoint"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$REPO_ROOT/config/download-sources.local.json" | head -n1 || true)
  if [[ -n "$DETECTED_HF_EP" ]]; then
    export HF_ENDPOINT="$DETECTED_HF_EP"
  fi
fi
ports=$(python "$REPO_ROOT/krea2_easy_ui/services.py" "$EASY_PORT" "$PRO_PORT" "$MONITOR_PORT")
read -r EASY_PORT PRO_PORT MONITOR_PORT <<< "$ports"
BIND_HOST="${KREA2_BIND_HOST:-0.0.0.0}"
export EASY_UI_PORT="$EASY_PORT"
export PRO_UI_PORT="$PRO_PORT"
export MIKAZUKI_PORT="$PRO_PORT"
export TRAIN_MONITOR_PORT="$MONITOR_PORT"
export LORA_ENABLE_ANIMA_FAST=0
export LORA_ENABLE_MUSUBI=1
export MUSUBI_PYTHON="${REPO_ROOT}/extensions/musubi_tuner/.venv/bin/python"

# 如果启动中途失败，只回收本次启动的子进程。
started=()
cleanup_started() {
  local pid
  for pid in "${started[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
  done
}
trap cleanup_started EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# 1. 启动训练监控服务
if [[ -f "$REPO_ROOT/train_monitor/server.py" ]]; then
  python "$REPO_ROOT/train_monitor/server.py" >> "$LOG_DIR/monitor.log" 2>&1 &
  started+=("$!")
fi

# 2. 启动 Next Trainer 专业版 WebUI
if [[ -f "$REPO_ROOT/gui.py" ]]; then
  python "$REPO_ROOT/gui.py" \
    --host "$BIND_HOST" \
    --port "$PRO_PORT" \
    --skip-prepare-environment \
    --disable-tensorboard \
    --disable-train-monitor \
    --disable-tageditor >> "$LOG_DIR/gui_pro.log" 2>&1 &
  started+=("$!")
fi

echo "============================================================"
echo " 🚀 正在启动 Krea 2 LoRA 训练服务"
echo " 👉 小白一键训练界面: http://${BIND_HOST}:${EASY_PORT}  (AutoDL/算家云请点击【自定义服务】)"
echo " 👉 专业版 Next Trainer: http://${BIND_HOST}:${PRO_PORT}"
echo "============================================================"

# 3. 前台启动小白一键训练 WebUI
python "$REPO_ROOT/krea2_easy_ui/app.py" --host "$BIND_HOST" --port "$EASY_PORT" --repo-root "$REPO_ROOT" &
easy_pid=$!
started+=("$easy_pid")
wait "$easy_pid"
