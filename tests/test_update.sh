#!/usr/bin/env bash
# 用本地 Git 和模拟的已安装实例验证单文件入口，无需网络、Conda 或 GPU。
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export HOME="$work/home" PATH="$work/bin:$PATH" GIT_ALLOW_PROTOCOL=file
export GIT_CONFIG_GLOBAL="$work/gitconfig"
export GIT_AUTHOR_NAME=Test GIT_COMMITTER_NAME=Test
export GIT_AUTHOR_EMAIL=test@example.invalid GIT_COMMITTER_EMAIL=test@example.invalid
export KREA2_AUTODL=0 KREA2_MORNAI_PROXY=0 KREA2_NETWORK_TURBO=0
unset LORA_NEXT_ROOT KREA2_SELF_UPDATED
src="$work/source"
root="$HOME/lora-scripts-next"
musubi="$root/extensions/musubi_tuner"
mkdir -p "$src/scripts" "$src/webui" "$work/bin" "$HOME/miniconda3/etc/profile.d" \
  "$musubi/.venv/bin" "$musubi/src/musubi_tuner" "$root/sd-models" "$root/output" "$root/config"
git init -q -b main "$root"
git init -q -b main "$src"
git config --global url."file://$src".insteadOf https://github.com/imthnio/chutuwork.git
# 隔离系统 Conda，并在进入完整安装分支之前直接让测试失败。
sed -e 's|"/root/miniconda3/|"/nonexistent/chutu-test/|g;s|"/opt/|"/nonexistent/chutu-test/|g' \
    -e '/^# 2\. 安装基础系统工具/,$d' install.sh > "$src/install.sh"
echo 'echo 意外进入重装分支 >&2; exit 99' >> "$src/install.sh"
cp "$src/install.sh" "$HOME/krea2-install.sh"
cp scripts/{platform,autodl,net_detect}.sh "$src/scripts/"
cat > "$src/start.sh" <<'STUB'
echo started >> "$HOME/start.log"
STUB
touch "$src/webui/"{index.html,gem_workflow.json,artists.json,app.py,studio.js,audio_backend.py,audio_setup.py,audio.js} "$musubi/src/musubi_tuner/krea2_train_network.py"
mkdir -p "$src/webui/snapref_runtime"
echo 'RUNTIME = 1' > "$src/webui/snapref_runtime/__init__.py"
echo 'conda() { [[ "$*" == "activate lora-next" ]]; }' > "$HOME/miniconda3/etc/profile.d/conda.sh"
printf '#!/bin/bash\nexit 1\n' > "$work/bin/curl"
cat > "$work/bin/python" <<'STUB'
#!/bin/bash
if [[ "$1" == */services.py && -e "$HOME/busy" ]]; then exit 8; fi
exit 0
STUB
chmod +x "$work/bin/"*
cp "$work/bin/python" "$musubi/.venv/bin/python"
cp "$work/bin/python" "$musubi/.venv/bin/accelerate"
if [[ "$(uname)" == Darwin ]]; then
  cat > "$work/bin/mv" <<'STUB'
#!/bin/bash
case "$1" in -T|-fT) shift ;; esac
exec /bin/mv "$@"
STUB
  chmod +x "$work/bin/mv"
fi
echo model > "$root/sd-models/keep"
echo lora > "$root/output/keep"
echo '{"net_region":"cn","model_hub":"modelscope"}' > "$root/config/krea2_hardware.json"
git -C "$src" add .
git -C "$src" commit -qm initial
run_update() { bash "$HOME/krea2-install.sh" --start > "$work/log" 2>&1; }
run_update || { cat "$work/log"; exit 1; }
grep -q '快速更新模式' "$work/log"
echo '新版' > "$src/webui/index.html"
git -C "$src" commit -qam update
touch "$HOME/busy"
if run_update; then exit 1; fi
[[ ! -s "$root/krea2_easy_ui/index.html" ]]
rm "$HOME/busy"
run_update || { cat "$work/log"; exit 1; }
cmp "$src/webui/index.html" "$root/krea2_easy_ui/index.html"
cmp "$src/webui/artists.json" "$root/krea2_easy_ui/artists.json"
for file in audio_backend.py audio_setup.py audio.js; do
  cmp "$src/webui/$file" "$root/krea2_easy_ui/$file"
done
cmp "$src/webui/snapref_runtime/__init__.py" "$root/krea2_easy_ui/snapref_runtime/__init__.py"
grep -q "^$(git -C "$src" rev-parse --short HEAD) " "$root/krea2_easy_ui/VERSION"
grep -q modelscope "$root/config/krea2_hardware.json"
[[ "$(cat "$root/sd-models/keep")" == model && "$(cat "$root/output/keep")" == lora ]]
run_update
# 模拟远端改写历史（amend / force-push）：工作区干净且在 main 分支时应自动对齐并完成更新。
old_head=$(git -C "$HOME/krea2xunlian" rev-parse HEAD)
echo '改写历史新版' > "$src/webui/index.html"
git -C "$src" commit -qa --amend -m "rewritten history"
run_update || { cat "$work/log"; exit 1; }
grep -q '检测到远端历史已改写，已自动对齐' "$work/log"
cmp "$src/webui/index.html" "$root/krea2_easy_ui/index.html"
[[ "$(git -C "$HOME/krea2xunlian" rev-parse "refs/krea2-backup/main-${old_head:0:7}")" == "$old_head" ]]
mv "$src" "$work/offline"
if run_update; then exit 1; fi
grep -q '已停止更新' "$work/log"
mv "$work/offline" "$src"
git -C "$HOME/krea2xunlian" checkout -qb local-work
if run_update; then exit 1; fi
git -C "$HOME/krea2xunlian" checkout -q main
echo local > "$HOME/krea2xunlian/webui/index.html"
if run_update; then exit 1; fi
[[ "$(cat "$HOME/krea2xunlian/webui/index.html")" == local ]]
[[ "$(grep -c started "$HOME/start.log")" == 4 ]]
echo "重复更新、历史改写自动对齐、任务保护、离线与本地修改测试通过"
