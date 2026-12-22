#!/usr/bin/env bash
# 只操作临时仓库和本地文件，测试不依赖网络或 GPU。
set -euo pipefail
cd "$(dirname "$0")/.."
for script in install.sh start.sh scripts/*.sh; do bash -n "$script"; done
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export GIT_AUTHOR_NAME=Test GIT_COMMITTER_NAME=Test
export GIT_AUTHOR_EMAIL=test@example.invalid GIT_COMMITTER_EMAIL=test@example.invalid
# shellcheck disable=SC1091
source scripts/net_detect.sh
unset GH_PREFIX
git init -q -b main "$work/source"
echo first > "$work/source/doc"
git -C "$work/source" add doc
git -C "$work/source" commit -qm first
fast_git_clone "$work/source" "$work/copy"
echo original > "$work/copy/keep"
if fast_git_clone "$work/source" "$work/copy"; then exit 1; fi
echo second > "$work/source/doc"
git -C "$work/source" commit -qam second
fast_git_sync "$work/source" "$work/copy"
[[ "$(cat "$work/copy/doc")" == second && "$(cat "$work/copy/keep")" == original ]]
echo local > "$work/copy/doc"
if fast_git_sync "$work/source" "$work/copy"; then exit 1; fi
[[ "$(cat "$work/copy/doc")" == local ]]
if KREA2_MODELS_DIR="$work/models" bash scripts/download_models.sh invalid; then exit 1; fi
[[ ! -e "$work/models" ]]
# A failed local validation must not overwrite an existing model or start a download.
mkdir -p "$work/models"
echo original > "$work/models/qwen_image_vae.safetensors"
if KREA2_MODELS_DIR="$work/models" MODEL_HUB=huggingface bash scripts/download_models.sh bf16 >"$work/check.log" 2>&1; then
  exit 1
fi
grep -q '已有文件校验失败' "$work/check.log"
[[ $(cat "$work/models/qwen_image_vae.safetensors") == original ]]
# AutoDL 只改默认端口，开机命令可重复安装，保留镜像原有脚本。
# shellcheck disable=SC1091
source scripts/autodl.sh
unset EASY_UI_PORT PRO_UI_PORT TRAIN_MONITOR_PORT KREA2_BIND_HOST
KREA2_AUTODL=1 krea2_use_autodl
if KREA2_AUTODL=0 krea2_use_autodl; then exit 1; fi
if KREA2_AUTODL=1 EASY_UI_PORT=9010 krea2_use_autodl; then exit 1; fi
if KREA2_AUTODL=1 KREA2_BIND_HOST=127.0.0.1 krea2_use_autodl; then exit 1; fi
hook="$work/startup"
starter="$work/训练 台.sh"
log="$work/启动 日志"
cat > "$starter" <<'EOF'
echo "$KREA2_AUTODL $LORA_NEXT_ROOT $1"
EOF
printf '#!/bin/bash\necho original\nexit 0\n' > "$hook"
cp "$hook" "$work/original"
for i in 1 2; do
  krea2_register_boot "$hook" "$work/project root" "$starter" "$log"
done
cmp "$work/original" "$hook".krea2-backup.*
[[ $(grep -c 'krea2-autodl-6008' "$hook") == 1 ]]
[[ $(bash "$hook") == original ]]
for _ in {1..50}; do
  if [[ -s "$log" ]]; then break; fi
  sleep 0.1
done
[[ $(cat "$log") == "1 $work/project root --boot" ]]
krea2_register_boot "$work/new" "$work" "$starter" "$log"
bash -n "$work/new"
ln -s "$hook" "$work/link"
if krea2_register_boot "$work/link" "$work" "$starter" "$log"; then exit 1; fi


source scripts/platform.sh
(
  unset AUTODL_CONTAINER_UUID RUNPOD_POD_ID VAST_CONTAINERLABEL VAST_TCP_PORT_22 EASY_UI_PORT PRO_UI_PORT TRAIN_MONITOR_PORT KREA2_BIND_HOST KREA2_AUTODL
  mkdir -p "$work/probe/etc"
  [[ "$(krea_platform "$work/probe")" == linux ]]
  [[ "$(RUNPOD_POD_ID=demo krea_platform "$work/probe")" == runpod ]]
  [[ "$(VAST_TCP_PORT_22=2222 krea_platform "$work/probe")" == vast ]]
  touch "$work/probe/etc/autodl-init"
  [[ "$(krea_platform "$work/probe")" == autodl ]]
  mkdir "$work/probe/.mornai"
  [[ "$(krea_platform "$work/probe")" == mornai ]]
  ( krea_instance_defaults mornai; [[ "$KREA2_BIND_HOST" == 127.0.0.1 ]] )
  export EASY_UI_PORT=7999 KREA2_BIND_HOST=localhost
  krea_instance_defaults mornai
  [[ "$EASY_UI_PORT" == 7999 && "$KREA2_BIND_HOST" == localhost ]]
)

fast_git_clone "file://$work/source" "$work/shallow"
[[ "$(git -C "$work/shallow" rev-list --count HEAD)" == 1 ]]
first=$(git -C "$work/source" rev-parse HEAD~1)
fast_git_clone "file://$work/source" "$work/pinned" --commit "$first"
[[ "$(git -C "$work/pinned" rev-parse HEAD)" == "$first" ]]
[[ "$(cat "$work/pinned/doc")" == first ]]
if fast_git_clone "file://$work/source" "$work/invalid" --commit no; then exit 1; fi
[[ ! -e "$work/invalid" ]]
(
  curl() {
    case "$*" in
      *hk.gh-proxy.com*) echo 0.5 >&2 ;;
      *gh-proxy.org*) echo 0.01 >&2; echo '<html>'; return ;;
      *) echo 2 >&2 ;;
    esac
    printf 'PK\003\004'
    head -c 65536 /dev/zero
  }
  _detect_github
  [[ "$GH_PREFIX" == https://hk.gh-proxy.com/ ]]
)
(
  _detect_github() { export GH_PREFIX="" NET_REGION=cn; }
  _probe_url_ms() {
    case "$1" in
      https://mirrors.nju.edu.cn/pytorch/whl/cu128/torch/) echo 50 ;;
      *) echo 99999 ;;
    esac
  }
  CUDA_EXTRA=cu128 detect_best_network
  [[ "$PYTORCH_INDEX_URL" == https://mirrors.nju.edu.cn/pytorch/whl/cu128 ]]
)
# Preview only. Standard HTTPS origins omit the port, custom ports must match.
default_gateway=$(bash scripts/mornai_https.sh studio.example.com 443 --preview)
custom_gateway=$(bash scripts/mornai_https.sh studio.example.com 18443 --preview)
grep -Fq 'https://studio[.]example[.]com(:443)?$' <<< "$default_gateway"
grep -Fq 'https://studio[.]example[.]com:18443$' <<< "$custom_gateway"
echo "脚本测试通过"
