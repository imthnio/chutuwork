# Krea 2 LoRA 一键全自动部署与小白训练台 (`krea2xunlian`)

基于 [Musubi_Krea2_部署手册.md](./Musubi_Krea2_部署手册.md) 打造，专为 **新购 GPU 云实例（AutoDL / RunPod / Vast.ai / 阿里云 / 纯净 Ubuntu）** 设计：

- **全自动硬件检测**：自动识别显卡型号、显存大小、CUDA 驱动版本、最大数据盘（如 `/root/autodl-tmp` / `/workspace`），自动软链接模型目录，避免撑爆系统盘。
- **国内/海外网络自适应 & 满速下载**：
  - 自动检测 GitHub 是否可直连；若受限或较慢，自动对 `ghfast.top` / `gh-proxy.com` / `mirror.ghproxy.com` 等镜像测速并切换最快源。
  - 自动测速 PyPI / PyTorch 镜像（清华 / 阿里 / 南大），使用 `uv` 并发极速安装双 Python 环境（`lora-next` + `musubi_tuner/.venv`）。
  - 自动在 HuggingFace 直连与 **ModelScope 魔搭国内高速源** 之间切换，并使用 `aria2c` **16 线程**满速断点续传下载 Krea 2 底模。
- **足够小白的网页训练界面（6006 端口）**：
  - 第 1 步：拖拽上传图片 + 输入触发词一键批量打标
  - 第 2 步：选类型（人物 / 画风 / 物体），无需懂任何复杂参数
  - 第 3 步：一键开始训练，实时查看进度与 Loss，完成后直接下载 `.safetensors`
  - 右上角保留「🔧 专业版 (6007)」入口（原版 `lora-scripts-next` WebUI）。

---

## 一键部署命令

### 1. 海外 / GitHub 可直连实例
```bash
bash <(curl -fsSL https://raw.githubusercontent.com/imthnio/krea2xunlian/main/install.sh) --start
```

### 2. 国内无法访问 GitHub 的实例（使用镜像一键拉取）
```bash
bash <(curl -fsSL https://ghfast.top/https://raw.githubusercontent.com/imthnio/krea2xunlian/main/install.sh) --start
```
*(若 `ghfast.top` 不可用，可替换为 `https://gh-proxy.com/https://raw.githubusercontent.com/...`)*

### 3. 如需安装时顺便自动下载好 Krea 2 底模
在命令末尾加上 `--with-models`：
```bash
bash <(curl -fsSL https://ghfast.top/https://raw.githubusercontent.com/imthnio/krea2xunlian/main/install.sh) --with-models --start
```

---

## 日常启动

安装完成后，以后每次开机只需运行：
```bash
bash /root/start_lora_next.sh
```
然后在浏览器打开实例的 **6006 端口**（AutoDL 用户在控制台点击 **「自定义服务」** 即可）。

---

## 目录说明

- `Musubi_Krea2_部署手册.md` — 原始完整架构与环境复刻手册
- `install.sh` — 一键全自动硬件/网络检测与环境安装脚本
- `start.sh` — 一键启动脚本（6006 小白界面 + 6007 专业版 + 6008 训练监控）
- `scripts/net_detect.sh` — GitHub / PyPI / PyTorch / ModelScope 智能测速与镜像切换
- `scripts/download_models.sh` — 16 线程 `aria2c` 极速模型下载脚本
- `webui/` — 零依赖 Krea 2 LoRA 小白训练网页前端与后端
