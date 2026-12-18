#!/usr/bin/env bash
# Keep shell settings scoped to installation and Studio processes.
krea_platform() {
  local prefix="${1:-}"
  if [[ -d "$prefix/.mornai" ]]; then
    echo mornai
  elif [[ -e "$prefix/etc/autodl-init" || -e "$prefix/etc/autodl-motd" || -n "${AUTODL_CONTAINER_UUID:-}" ]]; then
    echo autodl
  elif [[ -n "${RUNPOD_POD_ID:-}" ]]; then
    echo runpod
  elif [[ -n "${VAST_CONTAINERLABEL:-}${VAST_TCP_PORT_22:-}" ]]; then
    echo vast
  else
    echo linux
  fi
}

krea_instance_defaults() {
  local platform="$1"
  case "$platform" in
    mornai)
      # 8000/8001 commonly serve JupyterLab and ComfyUI. Leave both intact.
      export KREA2_BIND_HOST="${KREA2_BIND_HOST:-127.0.0.1}"
      echo "[晨涧云] 保留现有网页端口。请用 SSH 隧道或已配置登录保护的 HTTPS 入口。"
      ;;
    runpod|vast)
      echo "[$platform] 请将控制台的受保护入口映射到下方实际监听端口。"
      ;;
  esac
}
