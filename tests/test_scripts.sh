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
echo "脚本测试通过"
