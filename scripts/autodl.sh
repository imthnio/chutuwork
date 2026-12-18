#!/usr/bin/env bash
# 安装器和启动器共用。已有自定义端口或监听地址时保留手动设置。
krea2_use_autodl() {
  [[ -z "${EASY_UI_PORT:-}${PRO_UI_PORT:-}${TRAIN_MONITOR_PORT:-}${KREA2_BIND_HOST:-}" ]] || return 1
  case "${KREA2_AUTODL:-auto}" in
    1) return 0 ;;
    auto) [[ -e /etc/autodl-init || -e /etc/autodl-motd || -n "${AUTODL_CONTAINER_UUID:-}" ]] ;;
    *) return 1 ;;
  esac
}

krea2_ready() {
  curl --noproxy '*' -fs --max-time 3 http://127.0.0.1:6008/api/status |
    grep -F '"ui_version"' >/dev/null
}

# AutoDL.Art 在 ComfyUI 之前同步执行此脚本。后台启动，保留镜像原有命令。
krea2_register_boot() {
  local hook="$1" root="$2" start="$3" log="$4" tmp backup line
  local LC_ALL=C
  export LC_ALL
  local marker="# krea2-autodl-6008"
  printf -v line 'nohup env HOME=%q LORA_NEXT_ROOT=%q KREA2_AUTODL=1 bash %q --boot </dev/null >>%q 2>&1 & %s' \
    "$HOME" "$root" "$start" "$log" "$marker"
  if [[ -L "$hook" || ( -e "$hook" && ! -f "$hook" ) ]]; then
    echo "[提示] $hook 不是普通文件，已保留原样。" >&2
    return 1
  fi
  if [[ -f "$hook" ]]; then
    grep -Fxq "$line" "$hook" && return 0
    if grep -Fq "$marker" "$hook"; then
      echo "[提示] 已有其他 Krea 2 启动配置，已保留原样。" >&2
      return 1
    fi
    backup=$(mktemp "$hook.krea2-backup.XXXXXX") || return 1
    cp -p "$hook" "$backup" || return 1
    echo "[AutoDL] 已备份原开机脚本到 $backup"
  fi
  tmp=$(mktemp "$hook.krea2.XXXXXX") || return 1
  if [[ -f "$hook" ]]; then
    cp -p "$hook" "$tmp" || return 1
  else
    chmod 700 "$tmp" || return 1
  fi
  # 在可能存在的 exit 或前台服务之前插入，保留原有 shebang。
  if [[ -f "$hook" ]] && head -n 1 "$hook" | grep -q '^#!'; then
    { head -n 1 "$hook" && printf '\n%s\n' "$line" && tail -n +2 "$hook"; } >"$tmp" || return 1
  else
    printf '#!/bin/bash\n%s\n' "$line" >"$tmp" || return 1
    if [[ -f "$hook" ]]; then cat "$hook" >>"$tmp" || return 1; fi
  fi
  bash -n "$tmp" && mv -f "$tmp" "$hook"
}

krea2_start_installed() {
  local root="$1" start="$2" log="$HOME/.lora-next/logs/easy_ui.log" pid i
  if ! krea2_use_autodl; then
    exec bash "$start"
  fi
  mkdir -p "$(dirname "$log")"
  nohup bash "$start" </dev/null >>"$log" 2>&1 &
  pid=$!
  echo "[AutoDL] 正在启动出图工作台，日志保存到 $log"
  for ((i=0; i<60; i++)); do
    kill -0 "$pid" 2>/dev/null || break
    # 更新时旧进程可能还在响应。等新启动器完成端口检查并拉起自己的网页进程。
    if pgrep -P "$pid" -f '/krea2_easy_ui/app[.]py' >/dev/null && krea2_ready; then
      if grep -Eq '^[[:space:]]*(bash|sh)[[:space:]]+/etc/autodl[.]sh([[:space:]]|$)' /init/bin/customer.cmd.sh 2>/dev/null &&
         krea2_register_boot /etc/autodl.sh "$root" "$start" "$log"; then
        echo "[AutoDL] 已配置实例开机自启。"
      else
        echo "[提示] 无法自动配置此镜像的开机命令。下次开机可运行 bash $start" >&2
      fi
      echo "✅ 出图工作台已就绪，请在 AutoDL 的「应用实例」点击 WebUI-6008。可以关闭终端。"
      return 0
    fi
    sleep 1
  done
  echo "[错误] WebUI-6008 尚未就绪，请检查 $log" >&2
  tail -n 5 "$log" >&2
  return 1
}
