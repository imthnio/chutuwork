#!/usr/bin/env bash
# ==============================================================================
# 网络环境智能检测与极速镜像选择 (GitHub / PyPI / PyTorch / HuggingFace / ModelScope)
# 用法: source scripts/net_detect.sh
# ==============================================================================

# 1. AutoDL 学术加速（如有）
if [[ "${KREA2_NETWORK_TURBO:-0}" == 1 && -f /etc/network_turbo ]]; then
  echo "[网络] 按手动设置加载 /etc/network_turbo"
  # shellcheck disable=SC1091
  source /etc/network_turbo || true
fi

# 测速辅助：返回毫秒数，失败返回 99999（纯 awk 计算，不依赖 python3，禁用故障 IPv6 避免卡顿）
_probe_url_ms() {
  local url="$1"
  local timeout="${2:-4}"
  local out
  out=$(curl -4 -o /dev/null -sL -w "%{http_code} %{time_total}" --connect-timeout "$timeout" --max-time "$((timeout + 2))" "$url" 2>/dev/null || echo "000 99")
  local code="${out%% *}"
  local secs="${out##* }"
  if [[ "$code" =~ ^(200|204|301|302|307|308)$ ]]; then
    awk -v s="$secs" 'BEGIN { printf "%d", (s + 0) * 1000 }' 2>/dev/null || echo "1000"
  else
    echo "99999"
  fi
}

# 限制每条线路最多读取 1 MiB，避免不支持 Range 的镜像下载完整仓库。
_github_sample() {
  local prefix="$1" file="$2" url size
  url="${prefix}https://github.com/wochenlong/lora-scripts-next/archive/refs/heads/main.zip"
  curl -4fsL --proto '=https' --connect-timeout 4 --max-time 9 \
    -w '%{stderr}%{time_total}' "$url" 2>"$file.time" | head -c 1048576 >"$file" || :
  [[ "$(head -c 4 "$file" | od -An -tx1 | tr -d ' \n')" == 504b0304 ]] || return 0
  size=$(wc -c <"$file")
  awk -v n="$size" -v s="$(cat "$file.time")" 'BEGIN {
    if (s+0 > 0 && n >= 32768) printf "%d\n", n/s
  }' >"$file.rate"
}

github_mirrors=('' https://hk.gh-proxy.com/ https://gh-proxy.com/ https://gh-proxy.org/ https://ghproxy.net/ https://ghfast.top/)

_detect_github() {
  local tmp i pid rate best=0 pids=()
  tmp=$(mktemp -d) || return 1
  echo "[网络] 并行测试 GitHub 和镜像实际下载速度，每条最多读取 1 MiB"
  for i in "${!github_mirrors[@]}"; do
    _github_sample "${github_mirrors[i]}" "$tmp/$i" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid" || :; done
  export GH_PREFIX="" NET_REGION=cn
  for i in "${!github_mirrors[@]}"; do
    [[ -s "$tmp/$i.rate" ]] || continue
    rate=$(cat "$tmp/$i.rate")
    echo "  ${github_mirrors[i]:-GitHub}  $((rate/1024)) KiB/s"
    if (( rate > best )); then
      best="$rate"
      GH_PREFIX="${github_mirrors[i]}"
    fi
  done
  rm -rf -- "$tmp"
  if ((best == 0)); then
    echo "[网络] 未取得有效样本，依次尝试官方源及镜像"
  else
    if [[ -z "$GH_PREFIX" ]]; then NET_REGION=global; fi
    echo "[网络] GitHub 优先线路 ${GH_PREFIX:-官方直连}"
  fi
}

detect_best_network() {
  _detect_github
  # --- B. PyPI 镜像测速 ---
  local direct_pypi_ms
  direct_pypi_ms=$(_probe_url_ms "https://pypi.org/simple/pip/" 3)
  if [[ "$direct_pypi_ms" -lt 1200 && "${NET_REGION:-global}" == "global" ]]; then
    export PIP_INDEX_URL="https://pypi.org/simple"
    echo "[网络] PyPI 使用官方源 (${direct_pypi_ms}ms)"
  else
    local best_pypi="https://pypi.org/simple"
    local best_pypi_ms="$direct_pypi_ms"
    local pypi_mirrors=(
      "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
      "https://mirrors.aliyun.com/pypi/simple/"
      "https://pypi.mirrors.ustc.edu.cn/simple/"
    )
    for pm in "${pypi_mirrors[@]}"; do
      local ms
      ms=$(_probe_url_ms "${pm%/}/pip/" 3)
      if [[ "$ms" -lt "$best_pypi_ms" ]]; then
        best_pypi_ms="$ms"
        best_pypi="$pm"
      fi
    done
    export PIP_INDEX_URL="$best_pypi"
    echo "[网络] 已选定最快 PyPI 源: ${PIP_INDEX_URL} (${best_pypi_ms}ms)"
  fi
  export UV_DEFAULT_INDEX="$PIP_INDEX_URL"
  export UV_CONCURRENT_DOWNLOADS=16
  export PIP_DEFAULT_TIMEOUT=120

  # --- C. PyTorch Wheel 镜像测速 ---
  local cu="${CUDA_EXTRA:-cu128}"
  local official_pt="https://download.pytorch.org/whl/${cu}"
  local pt_ms
  pt_ms=$(_probe_url_ms "${official_pt}/torch/" 3)
  if [[ "$pt_ms" -lt 1500 && "${NET_REGION:-global}" == "global" ]]; then
    export PYTORCH_INDEX_URL="$official_pt"
  else
    local best_pt="$official_pt"
    local best_pt_ms="$pt_ms"
    local pt_mirrors=(
      "https://mirrors.tuna.tsinghua.edu.cn/pytorch-wheels/${cu}"
      "https://mirrors.aliyun.com/pytorch-wheels/${cu}"
      "https://mirror.nju.edu.cn/pytorch-wheels/${cu}"
    )
    for ptm in "${pt_mirrors[@]}"; do
      local ms
      ms=$(_probe_url_ms "${ptm}/torch/" 3)
      if [[ "$ms" -lt "$best_pt_ms" ]]; then
        best_pt_ms="$ms"
        best_pt="$ptm"
      fi
    done
    export PYTORCH_INDEX_URL="$best_pt"
  fi
  echo "[网络] 已选定 PyTorch 源: ${PYTORCH_INDEX_URL}"

  # --- D. 模型下载源 (HuggingFace vs ModelScope) ---
  local hf_ms ms_ms
  hf_ms=$(_probe_url_ms "https://huggingface.co/Comfy-Org/Krea-2/resolve/main/README.md" 4)
  ms_ms=$(_probe_url_ms "https://modelscope.cn/models/Comfy-Org/Krea-2/resolve/master/README.md" 4)

  if [[ "$hf_ms" -lt 1500 && "$hf_ms" -le "$ms_ms" ]]; then
    export MODEL_HUB="huggingface"
    export HF_ENDPOINT="https://huggingface.co"
    echo "[网络] 模型下载源: HuggingFace 直连 (${hf_ms}ms)"
  elif [[ "$ms_ms" -lt 99999 ]]; then
    export MODEL_HUB="modelscope"
    export HF_ENDPOINT="https://hf-mirror.com"
    echo "[网络] 模型下载源: ModelScope 魔搭国内高速源 (${ms_ms}ms)"
  else
    export MODEL_HUB="hf-mirror"
    export HF_ENDPOINT="https://hf-mirror.com"
    echo "[网络] 模型下载源: hf-mirror.com 镜像"
  fi
}

# 将 GitHub URL 转换为镜像 URL（若需要）
gh_url() {
  local url="$1"
  if [[ -n "${GH_PREFIX:-}" && "$url" == https://github.com/* ]]; then
    echo "${GH_PREFIX}${url}"
  elif [[ -n "${GH_PREFIX:-}" && "$url" == https://raw.githubusercontent.com/* ]]; then
    echo "${GH_PREFIX}${url}"
  else
    echo "$url"
  fi
}

# 普通仓库只取当前快照。固定版本只拉取指定提交，避免浅克隆后找不到旧提交。
fast_git_clone() {
  local repo_url="$1" target_dir="$2" commit="" tmp prefix ok
  local opts=(-c http.lowSpeedLimit=196608 -c http.lowSpeedTime=20)
  local routes=("${GH_PREFIX:-}")
  shift 2
  if [[ "${1:-}" == --commit ]]; then
    commit="${2:-}"
    [[ "$commit" =~ ^[0-9a-f]{40}$ ]] || return 1
    shift 2
  fi
  if [[ -L "$target_dir" || ( -e "$target_dir" && ( ! -d "$target_dir" || -n "$(ls -A -- "$target_dir")" ) ) ]]; then
    echo "[Git] 目标位置已有文件，保留不动：$target_dir" >&2
    return 1
  fi
  if [[ "$repo_url" == https://github.com/* ]]; then
    for prefix in "${github_mirrors[@]}"; do
      if [[ "$prefix" != "${GH_PREFIX:-}" ]]; then routes+=("$prefix"); fi
    done
  else
    routes=("")
  fi
  tmp=$(mktemp -d "${target_dir}.tmp.XXXXXX") || return 1
  for prefix in "${routes[@]}"; do
    echo "[Git] 仅下载所需版本 ${prefix}${repo_url}"
    ok=0
    if [[ -n "$commit" ]]; then
      if git init -q "$tmp/src" &&
         git -C "$tmp/src" remote add origin "$repo_url" &&
         git "${opts[@]}" -C "$tmp/src" fetch --no-tags --depth=1 "${prefix}${repo_url}" "$commit" &&
         [[ "$(git -C "$tmp/src" rev-parse FETCH_HEAD)" == "$commit" ]] &&
         git -C "$tmp/src" checkout -q --detach "$commit"; then ok=1; fi
    elif git "${opts[@]}" clone --depth=1 --single-branch --no-tags "$@" "${prefix}${repo_url}" "$tmp/src" &&
         git -C "$tmp/src" remote set-url origin "$repo_url"; then
      ok=1
    fi
    if ((ok)); then
      if [[ -d "$target_dir" ]]; then rmdir "$target_dir" || return 1; fi
      mv "$tmp/src" "$target_dir" || return 1
      rmdir "$tmp"
      export GH_PREFIX="$prefix"
      return 0
    fi
    rm -rf -- "$tmp/src"
  done
  rmdir "$tmp"
  return 1
}

# 极速同步/更新已有 git 仓库（拉取指定分支最新提交，低速自动熔断切换镜像，不删除原目录）
fast_git_sync() {
  local repo_url="$1"
  local target_dir="$2"
  local branch="${3:-main}"
  local git_speed_args=(-c http.lowSpeedLimit=50000 -c http.lowSpeedTime=15)

  if [[ ! -d "$target_dir/.git" ]]; then
    fast_git_clone "$repo_url" "$target_dir" --branch "$branch"
    return $?
  fi

  local changes
  changes=$(git -C "$target_dir" status --porcelain --untracked-files=no) || return 1
  if [[ -n "$changes" || "$(git -C "$target_dir" branch --show-current)" != "$branch" ]]; then
    echo "[Git] 保留已有修改或其他分支，跳过同步。" >&2
    return 1
  fi
  local candidates=()
  local primary_url
  primary_url=$(gh_url "$repo_url")
  candidates+=("$primary_url")

  if [[ "$repo_url" == https://github.com/* ]]; then
    local m
    for m in "${github_mirrors[@]}"; do
      if [[ "${m}${repo_url}" != "$primary_url" ]]; then candidates+=("${m}${repo_url}"); fi
    done
  fi

  for u in "${candidates[@]}"; do
    echo "[Git] 正在拉取更新: $u ($branch)"
    if git "${git_speed_args[@]}" -C "$target_dir" fetch --no-tags "$u" "$branch" >/dev/null 2>&1; then
      git -C "$target_dir" merge --ff-only --no-overwrite-ignore FETCH_HEAD || return 1
      return 0
    fi
  done

  return 1
}
