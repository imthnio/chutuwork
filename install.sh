#!/usr/bin/env bash
# ==============================================================================
# 出图工作台 一键全自动部署 & 增量更新脚本 (Musubi-Tuner + 小白训练 WebUI)
# 适配: AutoDL / RunPod / Vast.ai / 阿里云 / 腾讯云 / 纯净 Ubuntu GPU 实例
#
# 特性:
# - 全新实例: 自动检测硬件与最快网络源 -> 安装双 Python 环境 -> 部署小白 WebUI
# - 已安装实例: 再次运行自动进入【快速更新模式】，秒级更新 UI 网页/脚本/启动器，
#               跳过耗时的 PyTorch 重装，保留所有模型、数据集与已训练 LoRA
#
# 可选参数:
#   --start            部署/更新完成后立即启动（或重启）服务
#   --with-models      同时检查并补齐缺失的 Krea 2 模型
#   --with-audio       同时安装「GPT-SoVITS」语音工坊（GPT-SoVITS + Qwen3-TTS 0.6B + VoxCPM2 + RVC）
#   --force-reinstall  强制完整重装 Python 环境与依赖
#   --update-upstream  在更新模式下同步拉取上游 lora-scripts-next 最新代码
#   --no-self-update   跳过从 GitHub 自动拉取 krea2xunlian 最新代码（离线/本地调试用）
# ==============================================================================
set -euo pipefail

SELF_REPO_URL="https://github.com/imthnio/chutuwork.git"
BOOTSTRAP_DIR="${HOME}/krea2xunlian"

# Single-file bootstrap runs before the repository has been cloned.
if [[ -d /.mornai && -z "${HTTPS_PROXY:-}${https_proxy:-}${ALL_PROXY:-}${all_proxy:-}" && "${KREA2_MORNAI_PROXY:-auto}" != 0 ]]; then
  proxy=http://proxy.mornai.cn:7890
  if curl -fsSL --proxy "$proxy" --connect-timeout 4 --max-time 8 -o /dev/null https://raw.githubusercontent.com/imthnio/chutuwork/main/README.md; then
    export HTTPS_PROXY="$proxy"
    export NO_PROXY="${NO_PROXY:-${no_proxy:-}},localhost,127.0.0.1,.cn,mirrors.aliyun.com,hf-mirror.com,gh-proxy.com"
    echo "[晨涧云] 已验证学术加速，本次安装使用平台代理。"
  fi
fi
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-180}"

# 引导阶段：拉取/更新 krea2xunlian 仓库（官方优先，镜像并行测速 + 低速自动熔断切镜像，不误删旧目录）
_bootstrap_fetch_repo() {
  local target_dir="$1"
  if [[ "${KREA2_NETWORK_TURBO:-0}" == 1 && -f /etc/network_turbo ]]; then
    # shellcheck disable=SC1091
    source /etc/network_turbo || true
  fi

  local git_speed_args=(-c http.lowSpeedLimit=50000 -c http.lowSpeedTime=15)
  # 优先直连，避免最快的镜像仍在提供旧版脚本。
  local u current incoming unchanged=0
  local candidates=("$SELF_REPO_URL")

  # 引导仓库很小，同时探测各个入口，避免为离线镜像逐个等待超时。
  local mirrors=(https://hk.gh-proxy.com/ https://gh-proxy.com/ https://gh-proxy.org/ https://ghproxy.net/ https://ghfast.top/)
  local probes i pid pids=()
  probes=$(mktemp -d) || return 1
  for i in "${!mirrors[@]}"; do
    (
      if curl -4fsL --proto '=https' -o "$probes/$i" -w '%{time_total}' \
        --connect-timeout 3 --max-time 5 --max-filesize 524288 \
        "${mirrors[i]}https://raw.githubusercontent.com/imthnio/chutuwork/main/install.sh" >"$probes/$i.time" &&
        grep -q '^SELF_REPO_URL=' "$probes/$i"; then
        printf '%s %s\n' "$(cat "$probes/$i.time")" "$i"
      else
        printf '99 %s\n' "$i"
      fi
    ) >"$probes/$i.rank" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || :; done
  while read -r _ i; do
    candidates+=("${mirrors[i]}$SELF_REPO_URL")
  done < <(LC_ALL=C sort -n "$probes/"*.rank)
  rm -rf -- "$probes"

  if [[ -d "$target_dir/.git" ]]; then
    local changes
    changes=$(git -C "$target_dir" status --porcelain) || return 1
    if [[ -n "$changes" || "$(git -C "$target_dir" branch --show-current)" != main ]]; then
      echo "[引导] 存在本地修改或不在 main 分支，已停止更新并保留原文件。" >&2
      return 1
    fi
    current=$(git -C "$target_dir" rev-parse HEAD) || return 1
    for u in "${candidates[@]}"; do
      echo "[引导] 正在极速拉取最新版本: $u"
      local fetch_cmd=(git "${git_speed_args[@]}" -C "$target_dir" fetch --no-tags "$u" main)
      if command -v timeout >/dev/null 2>&1; then
        fetch_cmd=(timeout 25 "${fetch_cmd[@]}")
      fi
      if "${fetch_cmd[@]}" >/dev/null 2>&1; then
        incoming=$(git -C "$target_dir" rev-parse FETCH_HEAD) || return 1
        if [[ "$current" == "$incoming" ]]; then
          echo "[引导] 本地版本与该来源一致 (${current:0:7})。"
          [[ "$u" != "$SELF_REPO_URL" ]] || return 0
          unchanged=1
          continue
        fi
        if ! git -C "$target_dir" merge-base --is-ancestor "$current" "$incoming"; then
          if git -C "$target_dir" merge-base --is-ancestor "$incoming" "$current"; then
            if [[ "$u" == "$SELF_REPO_URL" ]]; then
              echo "[错误] 本地分支领先于 GitHub main，已保留本地提交并停止更新。" >&2
              return 1
            fi
            echo "[引导] 来源版本较旧，继续尝试其他来源。" >&2
            continue
          fi
          local cur_ts inc_ts
          cur_ts=$(git -C "$target_dir" show -s --format=%ct "$current" 2>/dev/null || echo 0)
          inc_ts=$(git -C "$target_dir" show -s --format=%ct "$incoming" 2>/dev/null || echo 0)
          if [[ "$u" != "$SELF_REPO_URL" ]] && (( inc_ts <= cur_ts )); then
            echo "[引导] 来源版本较旧或历史不同，保留当前版本。" >&2
            continue
          fi
          # 远端历史发生改写（如 rebase / force-push）：工作区干净且在 main 分支，备份旧提交后自动对齐。
          git -C "$target_dir" update-ref "refs/krea2-backup/main-${current:0:7}" "$current" 2>/dev/null || true
          git -C "$target_dir" reset --hard "$incoming" >/dev/null || return 1
          git -C "$target_dir" update-ref refs/remotes/origin/main "$incoming" || return 1
          echo "[引导] 检测到远端历史已改写，已自动对齐 ${current:0:7} → ${incoming:0:7}（旧提交已备份）"
          return 0
        fi
        git -C "$target_dir" merge --ff-only --no-overwrite-ignore "$incoming" || return 1
        git -C "$target_dir" update-ref refs/remotes/origin/main "$incoming" || return 1
        echo "[引导] 已更新 ${current:0:7} → ${incoming:0:7}"
        return 0
      fi
    done
    if ((unchanged)); then return 0; fi
    echo "[错误] 无法取得可快进的版本，已停止更新。原服务保持不变，请检查网络和仓库后重试。" >&2
    return 1
  fi

  if [[ -e "$target_dir" || -L "$target_dir" ]]; then
    echo "[错误] $target_dir 已存在且不是 Git 仓库，已保留目录中的全部文件。" >&2
    return 1
  fi
  local tmp_dir
  tmp_dir=$(mktemp -d "${target_dir}.tmp.XXXXXX") || return 1
  for u in "${candidates[@]}"; do
    echo "[引导] 正在克隆仓库: $u"
    if git "${git_speed_args[@]}" clone --depth 1 --branch main "$u" "$tmp_dir/repo" >/dev/null 2>&1; then
      git -C "$tmp_dir/repo" remote set-url origin "$SELF_REPO_URL" || return 1
      mv -T "$tmp_dir/repo" "$target_dir" || return 1
      rmdir "$tmp_dir"
      return 0
    fi
    rm -rf -- "$tmp_dir/repo"
  done
  rmdir "$tmp_dir"

  echo "[错误] 无法从 GitHub 或任何镜像拉取 krea2xunlian 仓库，请检查网络连接。" >&2
  return 1
}

# 解析命令行参数
WITH_MODELS=0
WITH_AUDIO=0
AUTO_START=0
FORCE_REINSTALL=0
UPDATE_UPSTREAM=0
NO_SELF_UPDATE=0
for arg in "$@"; do
  case "$arg" in
    --with-models) WITH_MODELS=1 ;;
    --with-audio) WITH_AUDIO=1 ;;
    --start) AUTO_START=1 ;;
    --force-reinstall) FORCE_REINSTALL=1 ;;
    --update-upstream) UPDATE_UPSTREAM=1 ;;
    --no-self-update) NO_SELF_UPDATE=1 ;;
    --update) ;;
    *) echo "[错误] 未知参数 $arg" >&2; exit 2 ;;
  esac
done

# 检测是否通过 curl | bash 或 bash <(curl ...) 单文件运行
SCRIPT_SOURCE="${BASH_SOURCE[0]:-$0}"
SCRIPT_DIR=""
if [[ -f "$SCRIPT_SOURCE" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_SOURCE")" 2>/dev/null && pwd || true)"
fi

if [[ -z "$SCRIPT_DIR" || ! -f "$SCRIPT_DIR/scripts/net_detect.sh" ]]; then
  if ((NO_SELF_UPDATE)); then
    echo "[错误] --no-self-update 请在完整仓库中运行。" >&2
    exit 2
  fi
  echo "[引导] 检测到远程单文件执行，正在同步最新 krea2xunlian 仓库到 $BOOTSTRAP_DIR ..."
  if ! command -v git >/dev/null && command -v apt-get >/dev/null; then
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git ca-certificates
  fi
  _bootstrap_fetch_repo "$BOOTSTRAP_DIR"
  [[ -f "$BOOTSTRAP_DIR/scripts/net_detect.sh" ]] || { echo "[错误] 仓库不完整" >&2; exit 1; }
  export KREA2_SELF_UPDATED=1
  exec bash "$BOOTSTRAP_DIR/install.sh" "$@"
fi

# 若在本地仓库直接运行且未做过自更新，先尝试拉取最新代码并重入新版 install.sh
if [[ "${KREA2_SELF_UPDATED:-0}" != "1" && "$NO_SELF_UPDATE" != "1" && -d "$SCRIPT_DIR/.git" ]]; then
  OLD_HEAD=$(git -C "$SCRIPT_DIR" rev-parse HEAD)
  echo "[自检] 正在检查出图工作台是否有最新版本..."
  _bootstrap_fetch_repo "$SCRIPT_DIR"
  if [[ "$OLD_HEAD" != "$(git -C "$SCRIPT_DIR" rev-parse HEAD)" ]]; then
    export KREA2_SELF_UPDATED=1
    exec bash "$SCRIPT_DIR/install.sh" "$@"
  fi
fi

# shellcheck source=scripts/autodl.sh
source "$SCRIPT_DIR/scripts/autodl.sh"

# 工具函数：纯数字清洗与 JSON 字符串转义
_clean_int() {
  local val
  val=$(echo "${1:-0}" | tr -dc '0-9')
  echo "${val:-0}"
}

_json_escape() {
  printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'
}

# 工具函数：读取网卡累计接收字节数（排除 lo，用于实时统计下载速度与预计剩余时间）
_net_rx_bytes() {
  if [[ -r /proc/net/dev ]]; then
    awk 'NR>2 {
      gsub(/:/, " ", $0);
      if ($1 != "lo") sum += $2;
    } END { printf "%.0f\n", sum + 0 }' /proc/net/dev 2>/dev/null || echo "0"
  else
    echo "0"
  fi
}

# 工具函数：运行耗时下载/安装命令，每 5 秒打印实时下载速度、已下载量与预计剩余时间 (ETA)
_run_with_speed_eta() {
  local label="$1"
  _setup_phase "$label"
  local est_mb="$2"
  shift 2

  local start_rx start_ts
  start_rx=$(_net_rx_bytes)
  start_ts=$(date +%s)

  echo "  ▶ 开始: ${label}（预计需下载约 ${est_mb} MB，每 5 秒更新实时速度与预计耗时）"

  "$@" &
  local cmd_pid=$!

  (
    local prev_rx="$start_rx"
    local prev_ts="$start_ts"
    while kill -0 "$cmd_pid" 2>/dev/null; do
      sleep 5
      kill -0 "$cmd_pid" 2>/dev/null || break
      local now_rx now_ts dt total_dt
      now_rx=$(_net_rx_bytes)
      now_ts=$(date +%s)
      dt=$(( now_ts - prev_ts ))
      [[ "$dt" -lt 1 ]] && dt=1
      total_dt=$(( now_ts - start_ts ))
      [[ "$total_dt" -lt 1 ]] && total_dt=1

      if [[ "$now_rx" -gt "$start_rx" ]]; then
        local status_line
        status_line=$(awk -v drx="$((now_rx - prev_rx))" -v dt="$dt" \
          -v trx="$((now_rx - start_rx))" -v tdt="$total_dt" -v est="$est_mb" 'BEGIN {
            cur_mb = drx / dt / 1048576.0;
            avg_mb = trx / tdt / 1048576.0;
            dl_mb  = trx / 1048576.0;
            if (cur_mb < 0) cur_mb = 0;
            if (dl_mb < est && avg_mb > 0.05) {
              rem = int((est - dl_mb) / avg_mb);
              if (rem >= 60) {
                eta = sprintf("约 %d分%02d秒", int(rem / 60), rem % 60);
              } else {
                eta = sprintf("约 %d秒", rem);
              }
            } else if (cur_mb < 0.05 && dl_mb > 10) {
              eta = "正在安装或等待网络";
            } else {
              eta = "等待安装命令完成";
            }
            printf "整机接收 %.0f MiB (本阶段估计 %.0f MiB) | 整机网速 %.2f MiB/s (均速 %.2f MiB/s) | 仅供参考 %s", dl_mb, est, cur_mb, avg_mb, eta;
          }')
        echo "  [进度] ${label} | ${status_line}"
        if [[ -n "${KREA2_PROGRESS_DIR:-}" ]]; then printf '%s\n' "$status_line" >"$KREA2_PROGRESS_DIR/network"; fi
      else
        echo "  [进度] ${label} | 已耗时 ${total_dt}秒（正在解析/安装依赖）..."
      fi
      prev_rx="$now_rx"
      prev_ts="$now_ts"
    done
  ) &
  local mon_pid=$!

  local rc=0
  wait "$cmd_pid" || rc=$?
  kill "$mon_pid" 2>/dev/null || true
  wait "$mon_pid" 2>/dev/null || true

  local end_ts elapsed
  end_ts=$(date +%s)
  elapsed=$(( end_ts - start_ts ))
  if [[ "$rc" -eq 0 ]]; then
    echo "  ✅ 完成: ${label}（耗时 ${elapsed}秒）"
  fi
  return "$rc"
}

# 工具函数：从已有硬件报告中读取指定字段，避免快速更新时覆盖网络区域配置
_read_hw_field() {
  local hw_file="$1"
  local key="$2"
  local fallback="$3"
  if [[ -f "$hw_file" ]]; then
    local v
    v=$(sed -n "s/.*\"${key}\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\".*/\1/p" "$hw_file" | head -n1 || true)
    if [[ -n "$v" ]]; then
      echo "$v"
      return 0
    fi
  fi
  echo "$fallback"
}

# 同目录临时文件，避免安装中断留下半份程序。
_install_file() {
  local tmp
  tmp=$(mktemp "$2.tmp.XXXXXX")
  install -m "$3" "$1" "$tmp"
  mv -fT "$tmp" "$2"
}

# 仅同步项目维护的程序文件
_sync_easy_ui_and_scripts() {
  local repo_root="$1"
  local start_script="$2"

  mkdir -p "$repo_root/krea2_easy_ui" "$repo_root/krea2_easy_scripts"
  local file
  for file in "$SCRIPT_DIR/webui/"*.py "$SCRIPT_DIR/webui/"*.js "$SCRIPT_DIR/webui/"*.css "$SCRIPT_DIR/webui/index.html" "$SCRIPT_DIR/webui/gem_workflow.json" "$SCRIPT_DIR/webui/artists.json"; do
    [[ -f "$file" ]] || continue
    _install_file "$file" "$repo_root/krea2_easy_ui/$(basename "$file")" 644
  done
  if [[ -d "$SCRIPT_DIR/webui/snapref_runtime" ]]; then
    mkdir -p "$repo_root/krea2_easy_ui/snapref_runtime"
    for file in "$SCRIPT_DIR/webui/snapref_runtime/"*; do
      case "$(basename "$file")" in
        *.py|LICENSE|UPSTREAM.md)
          _install_file "$file" "$repo_root/krea2_easy_ui/snapref_runtime/$(basename "$file")" 644
          ;;
      esac
    done
  fi
  if [[ -d "$SCRIPT_DIR/webui/preset_art" ]]; then
    mkdir -p "$repo_root/krea2_easy_ui/preset_art"
    for file in "$SCRIPT_DIR/webui/preset_art/"*.jpg; do
      [[ -f "$file" ]] || continue
      _install_file "$file" "$repo_root/krea2_easy_ui/preset_art/$(basename "$file")" 644
    done
  fi

  for file in "$SCRIPT_DIR/scripts/"*.sh; do
    [[ -f "$file" ]] || continue
    _install_file "$file" "$repo_root/krea2_easy_scripts/$(basename "$file")" 755
  done
  _install_file "$SCRIPT_DIR/start.sh" "$start_script" 755
  _install_file "$SCRIPT_DIR/start.sh" "$repo_root/start_krea2_easy.sh" 755

  # 写入版本标记，方便 WebUI 展示当前版本
  local ui_ver="local" version_tmp
  version_tmp=$(mktemp "$repo_root/krea2_easy_ui/VERSION.XXXXXX")
  if [[ -d "$SCRIPT_DIR/.git" ]]; then
    ui_ver=$(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null || echo "local")
  fi
  printf '%s (%s)\n' "$ui_ver" "$(date '+%Y-%m-%d %H:%M')" > "$version_tmp"
  chmod 644 "$version_tmp"
  mv -fT "$version_tmp" "$repo_root/krea2_easy_ui/VERSION"
}

echo "============================================================"
echo "   出图工作台 (Musubi-Tuner + 小白 WebUI)"
echo "============================================================"

# ------------------------------------------------------------------------------
# 1. 自动检测实例硬件、系统、CUDA 驱动与最佳数据盘
# ------------------------------------------------------------------------------
echo "[1/6] 正在检测实例硬件与磁盘配置..."

# shellcheck source=scripts/platform.sh
source "$SCRIPT_DIR/scripts/platform.sh"
KREA_PLATFORM=$(krea_platform)
echo "  - 实例类型 : $KREA_PLATFORM"
OS_NAME=$(uname -s)
ARCH_NAME=$(uname -m)
CPU_CORES=$(_clean_int "$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)")
RAM_GB=$(_clean_int "$(free -g 2>/dev/null | awk '/^Mem:/{print $2}' || echo 16)")

GPU_NAME="Unknown GPU"
GPU_COUNT=0
VRAM_MB=0
DRIVER_VER=0
if command -v nvidia-smi >/dev/null 2>&1; then
  RAW_GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 || true)
  [[ -n "$RAW_GPU_NAME" ]] && GPU_NAME="$RAW_GPU_NAME"
  GPU_COUNT=$(_clean_int "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l || echo 0)")
  VRAM_MB=$(_clean_int "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 || echo 0)")
  DRIVER_VER=$(_clean_int "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 | cut -d. -f1 || echo 0)")
fi
VRAM_GB=$(( (VRAM_MB + 512) / 1024 ))

# 与此项目固定的两套 PyTorch 环境保持一致
export CUDA_EXTRA="cu128"
if (( DRIVER_VER > 0 && DRIVER_VER < 570 )); then
  echo "[提示] 当前驱动较旧，请确认支持 CUDA 12.8，安装后将实测 GPU。"
fi

# 显存推荐精度
if [[ "$VRAM_MB" -ge 30000 ]]; then
  REC_PRECISION="bf16"
  REC_FP8="false"
  REC_SWAP=0
else
  REC_PRECISION="fp8"
  REC_FP8="true"
  REC_SWAP=12
fi

# 优先沿用已配置的目录，首次安装在可写数据盘中按可用空间选择。
REPO_ROOT="${LORA_NEXT_ROOT:-${HOME}/lora-scripts-next}"
DATA_DIR="${KREA2_DATA_DIR:-}"
if [[ -d "$REPO_ROOT/sd-models" ]]; then
  MODELS_ROOT=$(cd "$REPO_ROOT/sd-models" && pwd -P)
  DATA_DIR=$(dirname "$MODELS_ROOT")
elif [[ -e "$REPO_ROOT/sd-models" || -L "$REPO_ROOT/sd-models" ]]; then
  echo "[错误] 模型路径不是可用目录，请检查挂载：$REPO_ROOT/sd-models" >&2
  exit 1
else
  if [[ -z "$DATA_DIR" ]]; then
    best=-1
    for dir in "$HOME/autodl-tmp" /root/autodl-tmp /workspace /data /mnt/data /root/mornai-tmp; do
      [[ -d "$dir" && -w "$dir" ]] || continue
      available=$(df -Pk "$dir" | awk 'END {print $4}')
      if (( available > best )); then DATA_DIR="$dir"; best="$available"; fi
    done
  fi
  DATA_DIR="${DATA_DIR:-$HOME}"
  MODELS_ROOT="$DATA_DIR/sd-models"
fi
mkdir -p "$MODELS_ROOT/krea2"
_prepare_models() {
  if [[ ! -e "$REPO_ROOT/sd-models" && ! -L "$REPO_ROOT/sd-models" ]]; then
    ln -sT "$MODELS_ROOT" "$REPO_ROOT/sd-models"
  fi
  [[ -d "$REPO_ROOT/sd-models" ]] || { echo "[错误] 模型目录不可用" >&2; return 1; }
  # The training Python is available before the quick update. On first install
  # activate the newly created environment before running the same discovery.
  python "$SCRIPT_DIR/webui/shared_models.py" "$REPO_ROOT/sd-models/krea2"
}
WEB_PACKAGES=(fastapi==0.168.4 pydantic==2.14.4 starlette==1.11.2 uvicorn==0.58.0 pillow psutil)
_web_deps_current() {
  python - <<'PY' >/dev/null 2>&1
from importlib.metadata import version
assert version("fastapi") == "0.168.4"
assert version("pydantic") == "2.14.4"
assert version("starlette") == "1.11.2"
assert version("uvicorn") == "0.58.0"
PY
}
_install_web_packages() {
  local index="${PIP_INDEX_URL:-}"
  if [[ -z "$index" && -f "$REPO_ROOT/config/download-sources.local.json" ]]; then
    index=$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("pip_index_url") or "")' \
      "$REPO_ROOT/config/download-sources.local.json" 2>/dev/null || true)
  fi
  if [[ -n "$index" ]]; then
    uv pip install --python "$(command -v python)" --index-url "$index" "${WEB_PACKAGES[@]}"
  else
    uv pip install --python "$(command -v python)" "${WEB_PACKAGES[@]}"
  fi
}
DISK_FREE_GB=$(_clean_int "$(df -BG "$DATA_DIR" 2>/dev/null | awk 'NR==2{gsub(/G/,"",$4); print $4}' || df -k "$DATA_DIR" 2>/dev/null | awk 'NR==2{printf "%d", $4/1024/1024}' || echo 0)")

echo "  - 系统/架构 : $OS_NAME / $ARCH_NAME | CPU: ${CPU_CORES}核 | 内存: ${RAM_GB}GB"
echo "  - GPU 显卡  : ${GPU_NAME} x${GPU_COUNT} (${VRAM_GB}GB 显存, 驱动 ${DRIVER_VER})"
echo "  - CUDA 版本 : ${CUDA_EXTRA} | 推荐训练模式: ${REC_PRECISION} (省显存FP8=${REC_FP8})"
echo "  - 代码目录  : ${REPO_ROOT}"
echo "  - 模型数据盘: ${MODELS_ROOT} (可用空间 ${DISK_FREE_GB}GB)"

# 查找已有 Conda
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

START_SCRIPT="${HOME}/start_lora_next.sh"
MUSUBI_DIR="$REPO_ROOT/extensions/musubi_tuner"
MUSUBI_PY="$MUSUBI_DIR/.venv/bin/python"

# 检测是否属于“已安装实例”（走快速更新模式）
IS_INSTALLED=0
if [[ -d "$REPO_ROOT/.git" && -n "$CONDA_SH" ]]; then
  set +u
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  if conda activate lora-next; then
    if [[ -f "$REPO_ROOT/krea2_easy_ui/app.py" ]] && python -c "import psutil" 2>/dev/null; then
      python "$SCRIPT_DIR/webui/services.py" --check-idle "$REPO_ROOT"
    fi
    if [[ "$FORCE_REINSTALL" != "1" && -x "$MUSUBI_PY" && -x "$MUSUBI_DIR/.venv/bin/accelerate" &&
          -f "$MUSUBI_DIR/src/musubi_tuner/krea2_train_network.py" ]] &&
      python -c "import torch, fastapi, uvicorn, PIL, psutil, tomllib, pydantic" >/dev/null 2>&1 &&
      "$MUSUBI_PY" -c "import torch, accelerate, transformers, musubi_tuner" >/dev/null 2>&1; then
      IS_INSTALLED=1
    fi
  fi
  set -u
fi

# ------------------------------------------------------------------------------
# 快速更新分支：已安装实例再次运行脚本 -> 秒级更新 UI / 脚本 / 启动器
# ------------------------------------------------------------------------------
if [[ "$IS_INSTALLED" == "1" ]]; then
  # 旧版脚本可能装入了与 PyTorch 不同版本的 torchaudio，单独校正即可。
  for py in "$(command -v python)" "$MUSUBI_PY"; do
    if ! "$py" -c "import torch, torchaudio; assert torch.__version__ == torchaudio.__version__" 2>/dev/null; then
      torch_ver=$("$py" -c 'from importlib.metadata import version; print(version("torch"))')
      if [[ "$torch_ver" == *+cu128 ]]; then
        uv pip install --no-deps --python "$py" --index-url https://download.pytorch.org/whl/cu128 "torchaudio==$torch_ver"
        "$py" -c "import torchaudio"
      else
        echo "[提示] 自定义 PyTorch 环境，请检查 torchaudio 与 $torch_ver 是否匹配。"
      fi
    fi
  done
  echo ""
  echo "🔄 检测到当前实例已安装完整环境，自动进入【快速更新模式】！"
  echo "   （将自动更新 WebUI 网页、辅助脚本与启动器，保留所有模型与训练数据）"

  # Web 依赖已升级到带安全修复的 FastAPI/Starlette 与 Pydantic 2。
  # 旧实例仍走快速更新，但必须先把运行依赖同步到与新源码匹配的版本。
  if ! _web_deps_current; then
    echo "  - 正在升级 Web 运行依赖（FastAPI / Starlette / Pydantic）..."
    _install_web_packages
  fi

  # 刷新硬件配置报告（保留已有的网络区域配置）
  mkdir -p "$REPO_ROOT/config"
  PREV_NET_REGION=$(_read_hw_field "$REPO_ROOT/config/krea2_hardware.json" "net_region" "${NET_REGION:-global}")
  PREV_MODEL_HUB=$(_read_hw_field "$REPO_ROOT/config/krea2_hardware.json" "model_hub" "${MODEL_HUB:-huggingface}")
  cat > "$REPO_ROOT/config/krea2_hardware.json" <<EOF
{
  "platform": "$KREA_PLATFORM",
  "gpu_name": "$(_json_escape "$GPU_NAME")",
  "gpu_count": ${GPU_COUNT},
  "vram_mb": ${VRAM_MB},
  "vram_gb": ${VRAM_GB},
  "driver_major": ${DRIVER_VER},
  "cuda_extra": "${CUDA_EXTRA}",
  "recommended_precision": "${REC_PRECISION}",
  "recommended_fp8": ${REC_FP8},
  "recommended_blocks_to_swap": ${REC_SWAP},
  "data_dir": "$(_json_escape "$DATA_DIR")",
  "models_dir": "$(_json_escape "${REPO_ROOT}/sd-models/krea2")",
  "disk_free_gb": ${DISK_FREE_GB},
  "net_region": "${PREV_NET_REGION}",
  "model_hub": "${PREV_MODEL_HUB}"
}
EOF

  _prepare_models

  # 可选：更新上游 lora-scripts-next
  if [[ "$UPDATE_UPSTREAM" == "1" ]]; then
    # shellcheck disable=SC1091
    source "$SCRIPT_DIR/scripts/net_detect.sh"
    detect_best_network
    echo "[更新] 正在同步上游 lora-scripts-next 最新代码..."
    fast_git_sync "https://github.com/wochenlong/lora-scripts-next.git" "$REPO_ROOT" main || echo "[警告] 上游更新失败，保留当前版本"
  fi

  # 同步最新小白 WebUI、脚本与启动器
  _sync_easy_ui_and_scripts "$REPO_ROOT" "$START_SCRIPT"

  if [[ "$WITH_AUDIO" == "1" ]]; then
    echo "[更新] 正在检查 / 安装 GPT-SoVITS 语音工坊（GPT-SoVITS + Qwen3-TTS + VoxCPM2 + RVC）..."
    python "$REPO_ROOT/krea2_easy_ui/audio_setup.py" "$REPO_ROOT" || echo "[警告] 语音引擎安装未完成，可在网页「语音工坊」重试"
  fi

  if [[ "$WITH_MODELS" == "1" ]]; then
    export KREA2_MODELS_DIR="$REPO_ROOT/sd-models/krea2"
    bash "$REPO_ROOT/krea2_easy_scripts/download_models.sh" auto 0
  fi

  UI_VER_TXT=$(cat "$REPO_ROOT/krea2_easy_ui/VERSION" 2>/dev/null || echo "latest")
  echo ""
  echo "============================================================"
  echo " ✅ 出图工作台同步完成 (版本: ${UI_VER_TXT})"
  echo "============================================================"
  echo " - 已更新: WebUI 网页与后端、下载/网络脚本、一键启动脚本"
  echo " - 已保留: 所有已下载模型、训练图片与已生成的 LoRA 文件"

  if [[ "$AUTO_START" == "1" ]]; then
    echo " - 正在重启训练服务以加载最新页面..."
    echo "============================================================"
    krea2_start_installed "$REPO_ROOT" "$START_SCRIPT"
    exit 0
  else
    if pgrep -f "krea2_easy_ui/app.py" >/dev/null 2>&1; then
      echo " ⚠️  检测到旧版 WebUI 正在运行，请执行以下命令重启以加载新版页面："
      echo "    bash $START_SCRIPT"
    else
      echo " 👉 启动命令: bash $START_SCRIPT"
    fi
    echo "============================================================"
    exit 0
  fi
fi

# ------------------------------------------------------------------------------
# 2. 安装基础系统工具 (git / curl / aria2) 并检测最快网络源
# ------------------------------------------------------------------------------
# Show only stage names and numerical statistics. Never expose the install log.
unset KREA2_PROGRESS_DIR
setup_pid=""
_setup_phase() {
  if [[ -n "${KREA2_PROGRESS_DIR:-}" ]]; then printf '%s\n' "$1" >"$KREA2_PROGRESS_DIR/phase"; fi
}
_close_setup_view() {
  if [[ -n "$setup_pid" ]]; then
    kill "$setup_pid" 2>/dev/null || true
    wait "$setup_pid" 2>/dev/null || true
    setup_pid=""
    rm -rf -- "$KREA2_PROGRESS_DIR"
    unset KREA2_PROGRESS_DIR
  fi
}
if [[ "$AUTO_START" == 1 ]] && krea2_use_autodl; then
  view_python="${CONDA_SH%/etc/profile.d/conda.sh}/bin/python"
  if [[ -x "$view_python" ]]; then
    KREA2_PROGRESS_DIR=$(mktemp -d)
    export KREA2_PROGRESS_DIR
    _setup_phase "正在检测下载线路"
    "$view_python" "$SCRIPT_DIR/webui/install_view.py" 6008 "$KREA2_PROGRESS_DIR" "$$" &
    setup_pid=$!
    trap _close_setup_view EXIT
    echo "[AutoDL] 可在 WebUI-6008 查看安装进度，已有服务保持运行。"
  fi
fi

echo "[2/6] 正在检查基础工具与网络测速..."
if command -v apt-get >/dev/null 2>&1; then
  NEED_APT=()
  for pkg in git curl aria2 wget unzip ffmpeg; do
    tool="$pkg"
    [[ "$pkg" != aria2 ]] || tool=aria2c
    command -v "$tool" >/dev/null 2>&1 || NEED_APT+=("$pkg")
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
_setup_phase "正在准备 Python 运行环境"
echo "[3/6] 正在准备 Conda 环境..."
if [[ -z "$CONDA_SH" ]]; then
  echo "  - 未检测到 Conda，正在自动极速安装 Miniconda3..."
  MINICONDA_URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-${ARCH_NAME}.sh"
  if [[ "${NET_REGION:-global}" == "cn" ]]; then
    MINICONDA_URL="https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-${ARCH_NAME}.sh"
  fi
  installer=$(mktemp)
  curl -fSL --connect-timeout 15 --max-time 1200 --retry 2 "$MINICONDA_URL" -o "$installer"
  bash "$installer" -b -p "${HOME}/miniconda3"
  rm -f "$installer"
  CONDA_SH="${HOME}/miniconda3/etc/profile.d/conda.sh"
fi

set +u
# shellcheck disable=SC1090
source "$CONDA_SH"
set -u
echo "  - Conda 已就绪: $(command -v conda)"

# ------------------------------------------------------------------------------
# 4. 克隆 lora-scripts-next 并配置双 Python 环境 (按部署手册)
# ------------------------------------------------------------------------------
_setup_phase "正在获取训练项目"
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
  "platform": "$KREA_PLATFORM",
  "gpu_name": "$(_json_escape "$GPU_NAME")",
  "gpu_count": ${GPU_COUNT},
  "vram_mb": ${VRAM_MB},
  "vram_gb": ${VRAM_GB},
  "driver_major": ${DRIVER_VER},
  "cuda_extra": "${CUDA_EXTRA}",
  "recommended_precision": "${REC_PRECISION}",
  "recommended_fp8": ${REC_FP8},
  "recommended_blocks_to_swap": ${REC_SWAP},
  "data_dir": "$(_json_escape "$DATA_DIR")",
  "models_dir": "$(_json_escape "${REPO_ROOT}/sd-models/krea2")",
  "disk_free_gb": ${DISK_FREE_GB},
  "net_region": "${NET_REGION:-global}",
  "model_hub": "${MODEL_HUB:-huggingface}"
}
EOF


_setup_phase "正在复用已有模型并安装依赖"
echo "[5/6] 正在配置双 Python 环境 (lora-next + musubi_tuner/.venv)..."
# 5.1 WebUI 环境: lora-next (Python 3.11)
set +u
if ! conda env list | awk '$1 == "lora-next" {found=1} END {exit !found}'; then
  conda create -n lora-next python=3.11 -y
fi
conda activate lora-next
set -u
_prepare_models

pip install -U pip uv -i "$PIP_INDEX_URL"
_install_torch() {
  local py="$1" torch_version="$2" vision_version="$3"
  if [[ "$CUDA_EXTRA" == cu128 ]] && "$py" "$SCRIPT_DIR/webui/torch_stack.py" "$torch_version" "$PIP_INDEX_URL"; then
    return 0
  fi
  uv pip install --python "$py" --index-strategy unsafe-best-match \
    "torch==${torch_version}+${CUDA_EXTRA}" "torchvision==${vision_version}+${CUDA_EXTRA}" "torchaudio==${torch_version}+${CUDA_EXTRA}" \
    --index-url "$PYTORCH_INDEX_URL" \
    --extra-index-url "https://download.pytorch.org/whl/${CUDA_EXTRA}" \
    --extra-index-url "$PIP_INDEX_URL"
}
_run_with_speed_eta "安装 WebUI 环境 PyTorch 2.8.0 (${CUDA_EXTRA})" 3800 \
  _install_torch "$(command -v python)" 2.8.0 0.23.0
_run_with_speed_eta "安装 WebUI 项目依赖" 350 \
  uv pip install --python "$(command -v python)" -r "$REPO_ROOT/requirements.txt" --index-url "$PIP_INDEX_URL"
# 确保小白 WebUI 所需基础包已安装
_install_web_packages

# 5.2 Musubi 训练环境: extensions/musubi_tuner/.venv
MUSUBI_COMMIT="e0cbd8f3dfe38365b10f8bc790b980f8894e8ba1"
mkdir -p "$REPO_ROOT/extensions"
if [[ ! -d "$MUSUBI_DIR/.git" && ! -f "$MUSUBI_DIR/pyproject.toml" ]]; then
  fast_git_clone "https://github.com/kohya-ss/musubi-tuner.git" "$MUSUBI_DIR" --commit "$MUSUBI_COMMIT"
fi

cd "$MUSUBI_DIR"
if [[ ! -d ".venv" ]]; then
  uv venv .venv --python 3.11
fi

_run_with_speed_eta "安装 Musubi 训练环境 PyTorch 2.11.0 (${CUDA_EXTRA})" 3400 \
  _install_torch "$MUSUBI_PY" 2.11.0 0.26.0

_run_with_speed_eta "安装 Musubi-Tuner 及训练依赖" 450 \
  uv pip install --python "$MUSUBI_PY" -e "$MUSUBI_DIR" tensorboard bitsandbytes safetensors toml accelerate \
  --index-url "$PIP_INDEX_URL"

# ------------------------------------------------------------------------------
# 安装完成前验证两个环境的基本依赖与 GPU。
python -c "import fastapi, uvicorn, PIL, psutil, torch, torchaudio, torchvision"
"$MUSUBI_PY" -c "import accelerate, torch, torchaudio, torchvision, transformers, musubi_tuner; torch.cuda.init()"
# 6. 安装小白训练 WebUI 与一键启动脚本
# ------------------------------------------------------------------------------
_setup_phase "正在同步工作台文件"
echo "[6/6] 正在安装小白训练 WebUI 与启动脚本..."
_sync_easy_ui_and_scripts "$REPO_ROOT" "$START_SCRIPT"

if [[ "$WITH_AUDIO" == "1" ]]; then
  _setup_phase "正在安装语音工坊运行环境"
  echo "[GPT-SoVITS] 正在安装独立环境（GPT-SoVITS + Qwen3-TTS + VoxCPM2 + RVC）..."
  python "$REPO_ROOT/krea2_easy_ui/audio_setup.py" "$REPO_ROOT" || echo "[警告] 语音引擎安装未完成，可在网页「语音工坊」重试"
fi

_setup_phase "正在核对模型与工作台文件"
if [[ "$WITH_MODELS" == "1" ]]; then
  export KREA2_MODELS_DIR="$REPO_ROOT/sd-models/krea2"
  bash "$REPO_ROOT/krea2_easy_scripts/download_models.sh" auto 0
fi

echo ""
echo "============================================================"
echo " ✅ 出图工作台全部部署完成！"
echo "============================================================"
echo " 1. 启动命令: bash $START_SCRIPT"
echo " 2. 训练台入口请看启动时显示的端口，Anima-Gem 可在页面单独安装"
echo " 3. 模型存放目录: $REPO_ROOT/sd-models/krea2 (可在 WebUI 内一键极速下载)"
echo " 4. 后续更新界面: 再次运行同一条安装命令即可秒级增量更新"
echo "============================================================"

_close_setup_view
if [[ "$AUTO_START" == "1" ]]; then
  krea2_start_installed "$REPO_ROOT" "$START_SCRIPT"
fi
