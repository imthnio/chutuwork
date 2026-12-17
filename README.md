# Krea 2 LoRA 一键全自动部署与小白训练台 (`krea2xunlian`)

- **全自动硬件检测**：自动识别显卡型号、显存大小、CUDA 驱动版本、最大数据盘（如 `/root/autodl-tmp` / `/workspace`），自动软链接模型目录，避免撑爆系统盘。
- **国内/海外网络自适应 & 全链路满速下载**：
  - **海外直连实例**：自动识别 GitHub / PyPI / PyTorch / HuggingFace 官方直连，配合 `uv` 16 并发与 `aria2c` 16 线程跑满带宽。
  - **国内受限实例**：自动对 `gh-proxy.com` / `ghproxy.net` / `gh-proxy.org` 等多路镜像测速并置顶最快源，内置**低速自动熔断切换**（Git <50KB/s 或模型 <100KB/s 自动秒切下一个高速源），模型优先走 **ModelScope 魔搭国内高速源** + `aria2c` **16 线程**满速断点续传。
- **已安装实例秒级一键更新**：
  - 如果实例已经安装过，**再次运行同一条安装命令就会自动进入【快速更新模式】**，几秒钟内更新最新 WebUI 网页、脚本与启动器，自动跳过耗时的 PyTorch 重装，且**完好保留所有已下载模型、数据集与训练成品**。
- **足够小白的网页训练界面（6006 端口）**：
  - 第 1 步：拖拽上传图片 + 输入触发词一键批量打标
  - 第 2 步：选类型（人物 / 画风 / 物体），无需懂任何复杂参数
  - 第 3 步：一键开始训练，实时查看进度与 Loss，完成后直接下载 `.safetensors`
  - 右上角保留「🔧 专业版 (6007)」入口（原版 `lora-scripts-next` WebUI）。

---

## 💡 小白开实例怎么选配置（算家云 / AutoDL 等平台通用）

> 第一次租 GPU 机器不知道怎么点？照着下面 3 条选，**绝对不踩坑**：

### 1. 选什么基础镜像？（最重要）
- 🥇 **首选 `PyTorch` 镜像（最省事，开机即用）**：
  - 优先选 **`PyTorch 2.8.0 (CUDA 12.8)`**（与本环境完美对齐）。
  - 如果没有，选 **`PyTorch 2.7.0 (CUDA 12.6)`** 或 **`PyTorch 2.5.1 / 2.5.0 (CUDA 12.4, Ubuntu 22.04)`** 也完全可用（脚本会自动创建独立的 Python 3.11 环境，不用担心镜像自带 Python 版本不同）。
- 🥈 **备选纯净 `Ubuntu` 镜像**：
  - 选 **`Ubuntu 22.04`** 或 **`Ubuntu 24.04`** 也可以！脚本会自动帮你装好 Miniconda 和全部依赖，只是多花 2~3 分钟。
- ❌ **千万别选**：`CUDA 12.1` / `11.8` / `10.1` 或 `Ubuntu 18.04 / 20.04` 等老版本镜像，版本太旧会报错。

### 2. 选什么显卡（GPU）？
- **高画质推荐（32G 及以上显存）**：`RTX 5090 (32G)`、`RTX 4080S (32G)`、`RTX 4090 (48G)`、`A100 (80G)`。
- **性价比首选（24G 显存）**：`RTX 4090 (24G)`、`RTX 4090D (24G)`（脚本会自动识别 24G 显存并开启 FP8 省显存模式，训练+出图都很稳）。
- ❌ **不建议**：`RTX 3060 (12G)` 等 12G 显存卡，极易爆显存。

### 3. 选主机时的 2 个必看避坑点
1. **看数据盘容量（⚠️ 极易踩坑）**：很多平台默认只给 50GB 盘，而 Krea 2 底模 + 文本编码器 + 环境 + 缓存大约需要 **80~100GB**。开实例时请挑**可扩容空间充足**的主机，把数据盘扩到 **100GB 以上**！
2. **看宿主机驱动版本**：尽量选 **NVIDIA 驱动 `570` / `580` 以上（界面常显示 `CUDA 12.8` 或 `13.0`）** 的主机，避开 `550` 及以下老驱动。

---

## 一键部署命令

### 1. 海外 / GitHub 可直连实例
```bash
bash <(curl -fsSL https://raw.githubusercontent.com/imthnio/krea2xunlian/main/install.sh) --start
```

### 2. 国内无法访问 GitHub 的实例（使用镜像一键拉取）
```bash
bash <(curl -fsSL https://gh-proxy.com/https://raw.githubusercontent.com/imthnio/krea2xunlian/main/install.sh) --start
```
*(若 `gh-proxy.com` 不可用，可替换为 `https://ghproxy.net/https://raw.githubusercontent.com/...` 或 `https://gh-proxy.org/https://raw.githubusercontent.com/...`)*

### 3. 如需安装时顺便自动下载好 Krea 2 底模
在命令末尾加上 `--with-models`：
```bash
bash <(curl -fsSL https://gh-proxy.com/https://raw.githubusercontent.com/imthnio/krea2xunlian/main/install.sh) --with-models --start
```

### 4. 已安装实例如何一键更新（比如 UI 网页有更新时）
无需重装环境！**直接再次运行上面的同一条安装命令即可**（或本地运行 `bash ~/krea2xunlian/install.sh --start`）：
- 脚本会自动识别当前实例已安装完毕，进入 **【快速更新模式】**，自动拉取最新代码并同步新版 WebUI 网页、脚本与启动器；
- 不会重新下载模型、不会删除你的训练图片或 LoRA，也不会重复安装 PyTorch；
- 加上 `--start` 会自动重启服务让新版网页立即生效（刷新浏览器即可看到最新版本号）。
- 可选高级参数：`--force-reinstall`（强制完整重装环境）、`--update-upstream`（同步更新上游 `lora-scripts-next`）。

---

## 日常启动 & 自定义端口

安装完成后，以后每次开机只需运行：
```bash
bash /root/start_lora_next.sh
```
然后在浏览器打开实例的 **6006 端口**（AutoDL / 算家云用户在控制台点击 **「自定义服务」** 即可）。

如需自定义端口，可在启动前指定环境变量：
```bash
EASY_UI_PORT=6006 PRO_UI_PORT=6007 bash /root/start_lora_next.sh
```

---

## 目录说明

- `Musubi_Krea2_部署手册.md` — 原始完整架构与环境复刻手册
- `install.sh` — 一键全自动硬件/网络检测与环境安装脚本
- `start.sh` — 一键启动脚本（6006 小白界面 + 6007 专业版 + 6008 训练监控）
- `scripts/net_detect.sh` — GitHub / PyPI / PyTorch / ModelScope 智能测速与镜像切换
- `scripts/download_models.sh` — 16 线程 `aria2c` 极速模型下载脚本
- `webui/` — 零依赖 Krea 2 LoRA 小白训练网页前端与后端
