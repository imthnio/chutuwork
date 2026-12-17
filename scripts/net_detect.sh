#!/usr/bin/env bash
# ==============================================================================
# 网络环境智能检测与极速镜像选择 (GitHub / PyPI / PyTorch / HuggingFace / ModelScope)
# 用法: source scripts/net_detect.sh
# ==============================================================================

# 1. AutoDL 学术加速（如有）
if [[ -f /etc/network_turbo ]]; then
  echo "[网络] 检测到 AutoDL 学术加速 (/etc/network_turbo)，正在开启..."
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

detect_best_network() {
  echo "[网络] 正在自动检测全球/国内镜像连通性与延迟，为您匹配最快下载源..."

  # --- A. GitHub 直连 vs 镜像探测 ---
  export GH_PREFIX=""
  local direct_gh_ms
  direct_gh_ms=$(_probe_url_ms "https://raw.githubusercontent.com/wochenlong/lora-scripts-next/main/VERSION" 4)

  if [[ "$direct_gh_ms" -lt 1800 ]]; then
    echo "[网络] GitHub 直连畅通 (${direct_gh_ms}ms)，使用官方直连。"
    export GH_PREFIX=""
    export NET_REGION="global"
  else
    echo "[网络] GitHub 直连较慢或受限 (${direct_gh_ms}ms)，正在测速 GitHub 加速镜像..."
    local best_prefix=""
    local best_ms=99999
    local mirrors=(
      "https://gh-proxy.com/"
      "https://ghproxy.net/"
      "https://gh-proxy.org/"
      "https://hk.gh-proxy.com/"
      "https://ghfast.top/"
      "https://mirror.ghproxy.com/"
      "https://gh.llkk.cc/"
    )
    for m in "${mirrors[@]}"; do
      local test_url="${m}https://raw.githubusercontent.com/wochenlong/lora-scripts-next/main/VERSION"
      local ms
      ms=$(_probe_url_ms "$test_url" 4)
      echo "  - 测试镜像 ${m} -> ${ms}ms"
      if [[ "$ms" -lt "$best_ms" ]]; then
        best_ms="$ms"
        best_prefix="$m"
      fi
    done

    if [[ -n "$best_prefix" && "$best_ms" -lt 99999 ]]; then
      export GH_PREFIX="$best_prefix"
      echo "[网络] 已选定最快 GitHub 镜像: ${GH_PREFIX} (${best_ms}ms)"
    else
      export GH_PREFIX=""
      echo "[网络] 警告: 所有 GitHub 镜像测速均超时，将尝试直连或使用本地缓存。"
    fi
    export NET_REGION="cn"
  fi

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

# 极速 git clone（自动优先最快源，低速 <50KB/s 自动熔断并轮询备用镜像）
fast_git_clone() {
  local repo_url="$1"
  local target_dir="$2"
  shift 2
  if [[ -e "$target_dir" || -L "$target_dir" ]]; then
    if [[ ! -d "$target_dir" || -L "$target_dir" || -n "$(ls -A -- "$target_dir")" ]]; then
      echo "[Git] 目标位置已有文件，保留不动：$target_dir" >&2
      return 1
    fi
  fi
  local git_speed_args=(-c http.lowSpeedLimit=50000 -c http.lowSpeedTime=15)

  local primary_url
  primary_url=$(gh_url "$repo_url")
  echo "[Git] 正在极速克隆: $primary_url -> $target_dir"
  if git "${git_speed_args[@]}" clone "$@" "$primary_url" "$target_dir"; then
    return 0
  fi

  local fallback_mirrors=(
    "https://gh-proxy.com/"
    "https://ghproxy.net/"
    "https://gh-proxy.org/"
    "https://hk.gh-proxy.com/"
    "https://ghfast.top/"
    "https://mirror.ghproxy.com/"
    "https://gh.llkk.cc/"
  )
  for m in "${fallback_mirrors[@]}"; do
    local try_url="${m}${repo_url}"
    [[ "$try_url" == "$primary_url" ]] && continue
    echo "[Git] 切换备用镜像重试: $try_url"
    if git "${git_speed_args[@]}" clone "$@" "$try_url" "$target_dir"; then
      export GH_PREFIX="$m"
      return 0
    fi
  done

  if [[ "$primary_url" != "$repo_url" ]]; then
    echo "[Git] 镜像均不可用，最后尝试直连官方源: $repo_url"
    git "${git_speed_args[@]}" clone "$@" "$repo_url" "$target_dir"
    return $?
  fi
  return 1
}

# 极速同步/更新已有 git 仓库（拉取指定分支最新提交，低速自动熔断切换镜像，不删除原目录）
fast_git_sync() {
  local repo_url="$1"
  local target_dir="$2"
  local branch="${3:-main}"
  local git_speed_args=(-c http.lowSpeedLimit=50000 -c http.lowSpeedTime=15)

  if [[ ! -d "$target_dir/.git" ]]; then
    fast_git_clone "$repo_url" "$target_dir" --depth 1 --branch "$branch"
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

  local fallback_mirrors=(
    "https://gh-proxy.com/"
    "https://ghproxy.net/"
    "https://gh-proxy.org/"
    "https://hk.gh-proxy.com/"
    "https://ghfast.top/"
    "https://mirror.ghproxy.com/"
    "https://gh.llkk.cc/"
  )
  for m in "${fallback_mirrors[@]}"; do
    local try_url="${m}${repo_url}"
    [[ "$try_url" == "$primary_url" ]] && continue
    candidates+=("$try_url")
  done
  if [[ "$primary_url" != "$repo_url" ]]; then
    candidates+=("$repo_url")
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
