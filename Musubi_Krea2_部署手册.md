# Next-Musubi（Krea 2 LoRA 训练环境）复刻部署手册

> 本文仅记录原始镜像的手动部署方式。当前训练台的端口、双环境版本、自动更新和本地分词器配置以 [README](README.md) 和 `install.sh` 为准。请勿用第 5 节的旧启动器覆盖当前脚本。

> **来源实测**：基于 AutoDL `Next-Musubi`（`kI22DlyiUB:v1.0.0`）RTX 4080 SUPER 32G 实例实机排查整理。  
> **用途**：下次使用纯净 Ubuntu/PyTorch 实例（无预装镜像）时，按本手册即可完整复刻同一套 Krea 2 LoRA 训练环境（含 WebUI + `musubi-tuner`）。

---

## 1. 这套镜像的核心架构

`Next-Musubi` 并不是单独写的训练器，而是由以下 4 部分组成：

1. **主项目（WebUI + 调度层）**：`https://github.com/wochenlong/lora-scripts-next.git`（克隆于 `/root/lora-scripts-next`）
2. **核心训练后端**：`extensions/musubi_tuner`（内置于 `lora-scripts-next`）
3. **双 Python 环境隔离**：
   - **WebUI 环境**（Conda `lora-next`）：PyTorch `2.8.0+cu128`（CUDA 12.8），运行 `gui.py`（6006 端口）和 `train_monitor/server.py`（6008 端口）。
   - **Musubi 训练环境**（`extensions/musubi_tuner/.venv`）：PyTorch `2.11.0+cu128`（CUDA 12.8），通过 `MUSUBI_PYTHON` 环境变量指定。
4. **模型目录（`/root/lora-scripts-next/sd-models`）**：
   - AutoDL 镜像里是通过 `/.autodl/...` 公共模型库软链接挂载（不占本地盘）。
   - 自建纯净实例时，把模型下载放到对应目录即可（推荐放数据盘再软链）。

---

## 2. 硬件与基础环境要求

- **GPU**：建议 **24 GB 显存及以上**（如 RTX 4080S 32G / RTX 4090 / RTX 5090）
- **系统**：Ubuntu 22.04 LTS + NVIDIA 驱动（支持 CUDA 12.8）
- **磁盘**：若自行下载 `krea2_raw` 底模，数据盘建议 **≥ 80~100 GB**（含底模、编码器、缓存、输出权重）

---

## 3. 从零复刻安装步骤（纯净实例）

### 3.1 开启加速与拉取代码

```bash
# AutoDL 实例可先开启学术加速
if [ -f /etc/network_turbo ]; then source /etc/network_turbo; fi

cd /root
git clone https://github.com/wochenlong/lora-scripts-next.git
cd /root/lora-scripts-next
```

### 3.2 配置双 Python 环境

1. **创建 WebUI 的 Conda 环境（`lora-next`）**：
   ```bash
   conda create -n lora-next python=3.11 -y
   conda activate lora-next

   # 安装 PyTorch (CUDA 12.8)
   pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
   # 安装项目依赖与 uv
   pip install -r requirements.txt uv
   ```

2. **创建 `musubi_tuner` 独立训练虚拟环境**：
   ```bash
   cd /root/lora-scripts-next/extensions/musubi_tuner
   uv venv .venv --python 3.11
   source .venv/bin/activate

   # 安装 PyTorch (CUDA 12.8) 与 musubi-tuner 依赖
   uv pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
   uv pip install -e .
   ```
   *(注：若新版依赖有变动，也可直接执行仓库自带的 `setup_environment.py` 或 `run_gui.sh` 初始化。)*

---

## 4. 准备 Krea 2 训练模型（`sd-models/krea2/`）

在 `/root/lora-scripts-next/sd-models/krea2/` 下放入（或从数据盘软链接）以下文件：

| 文件名 | 用途 | 说明 / 来源 |
| :--- | :--- | :--- |
| `krea2_raw_bf16.safetensors` | **训练主底模（必选）** | HuggingFace `krea/Krea-2-Raw`（`raw.safetensors`） |
| `krea2_raw_fp8_scaled.safetensors` | 供兼容的外部工具使用。当前训练台从 BF16 动态量化 | 24G 显存预算紧张时可用 |
| `qwen3_vl_4b.safetensors` | **文本编码器（必选）** | `krea/Krea-2-Raw/text_encoder/model.safetensors` |
| `qwen3-vl-tokenizer/` | **分词器目录（必选）** | 需包含 `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja` |
| `qwen_image_vae.safetensors` | **VAE（必选）** | `krea/Krea-2-Raw/vae/diffusion_pytorch_model.safetensors` |
| `krea2_turbo_bf16.safetensors` / `fp8_scaled` | 生图采样/推理（可选） | `krea/Krea-2-Turbo` |

*(若模型放在数据盘 `/root/autodl-tmp/sd-models`，执行 `ln -s /root/autodl-tmp/sd-models /root/lora-scripts-next/sd-models` 即可。)*

---

## 5. 一键启动脚本复刻（`start_lora_next.sh`）

将以下内容保存为 `/root/start_lora_next.sh` 并 `chmod +x /root/start_lora_next.sh`：

```bash
#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/root/lora-scripts-next"
LOG_DIR="$HOME/.lora-next/logs"
mkdir -p "$LOG_DIR" "$REPO_ROOT/config/autosave" "$REPO_ROOT/logs" "$REPO_ROOT/output"

source /root/miniconda3/etc/profile.d/conda.sh
conda activate lora-next

if [[ -f /etc/network_turbo ]]; then
  source /etc/network_turbo
fi

cd "$REPO_ROOT"
export OMP_NUM_THREADS=1
export HF_HOME="huggingface"
export PYTHONUTF8=1
export MIKAZUKI_PORT=6006
export TRAIN_MONITOR_PORT=6008
export LORA_ENABLE_ANIMA_FAST=0
export LORA_ENABLE_MUSUBI=1
export MUSUBI_PYTHON="/root/lora-scripts-next/extensions/musubi_tuner/.venv/bin/python"

# 启动训练监控服务（6008）
python "$REPO_ROOT/train_monitor/server.py" >> "$LOG_DIR/monitor.log" 2>&1 &

# 启动 Next Trainer WebUI（6006）
python gui.py \
  --listen \
  --host 0.0.0.0 \
  --port 6006 \
  --skip-prepare-environment \
  --disable-tensorboard \
  --disable-train-monitor \
  --disable-tageditor
```

运行后在平台控制台打开 **`6006` 端口（自定义服务）** 即可进入 Next Trainer 训练界面。
