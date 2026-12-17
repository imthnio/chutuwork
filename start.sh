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
export EASY_UI_PORT="$EASY_PORT"
export PRO_UI_PORT="$PRO_PORT"
export MIKAZUKI_PORT="$PRO_PORT"
export TRAIN_MONITOR_PORT="$MONITOR_PORT"
export LORA_ENABLE_ANIMA_FAST=0
export LORA_ENABLE_MUSUBI=1
export MUSUBI_PYTHON="${REPO_ROOT}/extensions/musubi_tuner/.venv/bin/python"

# 清理占用端口的旧进程（兼容精简镜像无 fuser / lsof / ss 的场景，内置纯 Python /proc 兜底）
_kill_port() {
  local port="$1"
  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${port}/tcp" >/dev/null 2>&1 || true
  elif command -v lsof >/dev/null 2>&1; then
    local pids
    pids=$(lsof -ti "tcp:${port}" 2>/dev/null || true)
    if [[ -n "$pids" ]]; then
      kill -TERM $pids >/dev/null 2>&1 || true
    fi
  elif command -v ss >/dev/null 2>&1; then
    local pids
    pids=$(ss -lptn "sport = :${port}" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
    if [[ -n "$pids" ]]; then
      kill -TERM $pids >/dev/null 2>&1 || true
    fi
  else
    python - "$port" <<'PY' 2>/dev/null || true
import os, signal, sys, time
target_port = int(sys.argv[1])
inodes = set()
for proc_net in ("/proc/net/tcp", "/proc/net/tcp6"):
    try:
        with open(proc_net, "r", encoding="utf-8") as f:
            next(f, None)
            for line in f:
                parts = line.split()
                if len(parts) < 10 or parts[3] != "0A":
                    continue
                port_hex = parts[1].split(":")[-1]
                if int(port_hex, 16) == target_port:
                    inodes.add(f"socket:[{parts[9]}]")
    except OSError:
        pass
if not inodes:
    sys.exit(0)
my_pids = {os.getpid(), os.getppid()}
pids = set()
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid in my_pids:
        continue
    fd_dir = f"/proc/{pid}/fd"
    try:
        for fd in os.listdir(fd_dir):
            try:
                if os.readlink(f"{fd_dir}/{fd}") in inodes:
                    pids.add(pid)
                    break
            except OSError:
                pass
    except OSError:
        pass
for pid in pids:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
if pids:
    time.sleep(1.5)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
PY
  fi
}

for port in "$EASY_PORT" "$PRO_PORT" "$MONITOR_PORT"; do
  _kill_port "$port"
done
# 兜底清理旧的小白 WebUI / 专业版进程
pkill -f "krea2_easy_ui/app.py" >/dev/null 2>&1 || true
sleep 1

# 1. 启动训练监控服务
if [[ -f "$REPO_ROOT/train_monitor/server.py" ]]; then
  python "$REPO_ROOT/train_monitor/server.py" >> "$LOG_DIR/monitor.log" 2>&1 &
fi

# 2. 启动 Next Trainer 专业版 WebUI
if [[ -f "$REPO_ROOT/gui.py" ]]; then
  python "$REPO_ROOT/gui.py" \
    --listen \
    --host 0.0.0.0 \
    --port "$PRO_PORT" \
    --skip-prepare-environment \
    --disable-tensorboard \
    --disable-train-monitor \
    --disable-tageditor >> "$LOG_DIR/gui_pro.log" 2>&1 &
fi

echo "============================================================"
echo " 🚀 Krea 2 LoRA 训练服务已启动！"
echo " 👉 小白一键训练界面: http://0.0.0.0:${EASY_PORT}  (AutoDL/算家云请点击【自定义服务】)"
echo " 👉 专业版 Next Trainer: http://0.0.0.0:${PRO_PORT}"
echo "============================================================"

# 3. 前台启动小白一键训练 WebUI
exec python "$REPO_ROOT/krea2_easy_ui/app.py" --host 0.0.0.0 --port "$EASY_PORT" --repo-root "$REPO_ROOT"
