# Krea 2 LoRA 一键训练台

在 Linux GPU 实例上安装 Next Trainer、Musubi 和中文训练台。上传图片，选日漫角色、通用人物、画风或物体预设，即可训练 LoRA、预览进度、下载成品和出图。

## 实例怎么选

- 建议使用 Ubuntu 22.04 或 24.04、NVIDIA 驱动 570 或更高，以及支持 CUDA 12.8 的 GPU。安装脚本使用 Python 3.11，分别为网页和训练器安装 PyTorch 2.8.0 和 2.11.0。
- 显存建议至少 24 GB。小于 30000 MiB 时自动启用动态 FP8 和显存块交换。如果显存吃紧，先将训练分辨率调到 768 或 512。
- 自行下载模型建议预留 100 GB 以上空间。脚本优先复用现有模型目录和 AutoDL 公共模型。第一次安装会在可写的 `/root/autodl-tmp`、`/workspace` 和 `/data` 中选择可用空间最多的目录，也可用 `KREA2_DATA_DIR` 指定。没有可用数据盘时使用用户主目录。

## 安装与更新

在实例的终端执行。使用有权限管理实例的账号，先确认代码来源可信。

```bash
curl -fSL --connect-timeout 15 --max-time 120 https://raw.githubusercontent.com/imthnio/krea2xunlian/main/install.sh -o ~/krea2-install.sh && bash ~/krea2-install.sh --start
```

如果实例无法直连 GitHub，可以在能连接 GitHub 的电脑上下载仓库后上传到实例，再在仓库内执行以下命令。脚本会探测 GitHub、PyPI、PyTorch 和模型下载源，必要时使用第三方镜像。使用镜像前请确认自己信任相应服务。

```bash
bash install.sh --no-self-update --start
```

也可直接使用镜像下载引导脚本。

```bash
curl -fSL --connect-timeout 15 --max-time 120 https://gh-proxy.com/https://raw.githubusercontent.com/imthnio/krea2xunlian/main/install.sh -o ~/krea2-install.sh && bash ~/krea2-install.sh --start
```

已安装的实例在仓库内执行 `bash ~/krea2xunlian/install.sh --start` 即可更新。已有环境通过检查时只同步程序文件，旧版音频包与 PyTorch 不匹配时单独修正。存在本地修改、分支不同或无法快进合并时不会强制覆盖。更新后以「运行环境 → 模型检查与下载」中的提交号为准。

| 可选参数 | 作用 |
| --- | --- |
| `--with-models` | 检查并补齐训练所需模型 |
| `--start` | 安装后启动服务。重启前先等待现有任务完成 |
| `--no-self-update` | 使用当前仓库的代码，跳过本项目的在线更新 |
| `--update-upstream` | 快速更新时同步上游 Next Trainer |
| `--force-reinstall` | 重新执行完整环境安装 |

## 启动与访问

```bash
bash ~/start_lora_next.sh
```

默认小白训练台使用 6006，专业版使用 6007，监控使用 6008。默认端口被其他程序占用时，自动尝试 16006、16007、16008，以终端实际输出为准。手动指定的端口冲突时会提示更换。云平台需要为实际端口配置访问入口。专业版链接在平台按域名映射端口时需从平台另行打开。

训练台有直接管理文件和启动任务的权限。请使用有访问控制的云平台入口，避免向公网直接开放。也可以仅监听实例本机，再用 SSH 转发。

```bash
KREA2_BIND_HOST=127.0.0.1 EASY_UI_PORT=16006 PRO_UI_PORT=16007 TRAIN_MONITOR_PORT=16008 bash ~/start_lora_next.sh
```

在自己的电脑上将下方的 SSH 端口和地址替换成实例信息，连接后打开 <http://127.0.0.1:16006>。

```bash
ssh -N -L 16006:127.0.0.1:16006 -L 16007:127.0.0.1:16007 -p SSH端口 用户名@实例地址
```

## 训练和出图

1. 检查模型。缺少文件时点击网页的下载按钮。训练和推理都从 BF16 底模启动，省显存模式由 Musubi 在加载时动态量化。预量化的 Comfy FP8 文件可保留，不能代替此训练器要求的 BF16 底模。Turbo 用于出图和训练预览，可选装。
2. 上传 PNG、JPEG、WebP 或 BMP 图片，每张不超过 30 MB。重名自动编号。批量打标默认只补触发词，勾选覆盖并确认后才替换已有描述。
3. 选择预设，点击「训练前检查」。显存块交换范围为 0 到 26。开启 Turbo 训练预览时设为 0，预览图保存在 `output/sample`。
4. 在「文件管理」中下载、重命名或删除文件。重复训练同一项目时新模型会自动加后缀。出图可使用自训或上传的 LoRA，单个上传文件不超过 2 GB。一次最多出 20 张，按种子逐张生成。

上传图片或 LoRA、补齐底模、下载成品或图片时，右下角的「传输任务」会显示进度、速度和预计剩余时间。点击标题可收起列表。浏览器上传和下载时请保持网页打开。图片按整批原文件大小统计，服务器保存校验成功后才标记完成。底模按当前文件显示进度，全部剩余时间还会计入后续缺失文件的估计大小。速度不稳定或总大小未知时，暂不显示倒计时。

默认工作目录为 `~/lora-scripts-next`。若使用 `LORA_NEXT_ROOT`，安装和启动时应设置相同的值。训练图片和缓存位于 `data/krea2_easy`，自训成品位于 `output`，手动上传的 LoRA 位于 `loras_uploaded`，生成图片位于 `output_images`。关闭或退租实例前请另行备份这些数据。

### 设定图、训练进度和批量管理

- 在「训练图片」选择「角色设定图智能拆分」。浏览器按色块、轮廓和肤色找出候选区域，检查尺寸和清晰度。浅色背景、分隔清晰的设定图效果较好。请检查相邻人物、背影、浅色头发及独立物件，可拖动补框或点「重框」。只有确认勾选的区域才会按原像素导出 PNG 并上传。
- 训练开始更新权重后，训练概览会按平均步速估算剩余时间。点击「本轮结束后保存并停止」并确认，当前轮跑完后会保存最终模型，非定期保存轮也有效。最后一轮自动保存。若 Musubi 版本不支持该功能，按钮会隐藏。
- 在「图像生成」添加多个人物和画风，逐项选用兼容 Krea 2 的 LoRA、设置强度和可选触发词。人物可从 0.8、画风从 0.5 试起。所有模型影响整张图，可能混合角色特征，建议写清各自的位置、服装和动作。
- 训练图可多选删除，对应的描述和特征缓存一并移除。生成图片可多选下载原图 ZIP 或删除。「文件管理」分开列出训练成品和上传的 LoRA。

### 退租前清理

先下载要保留的文件，结束任务，再到「文件管理 → 退租前清理」查看清单，输入「清除隐私」并确认。清理涵盖全部训练项目、上传模型、生成图片、训练历史和保存的方案，也包括共用 `output` 目录里的权重、续训状态和图片。保留底模、分词器和运行环境。此操作不提供撤销，不处理其他应用目录、平台快照或本机备份，也不保证磁盘数据无法恢复。

## 日漫角色和画风怎么选

- **日漫角色**适合同一个角色的不同姿势、表情和服装。每张图用同一个专属触发词，补充会变化的内容。尽量用单人图，先排除重复图和水印。
- **艺术风格**适合多个不同角色共享一种线条、上色或光影。用自然句区分人物、动作和场景，避免让某个角色与画风绑定。真人用「通用人物」，产品外形用「商品物件」。

预设按图片数调整轮数和重复次数。单卡、每批 1 张、梯度累积为 1 时，更新步数等于图片数 × 单图重复次数 × 轮数。例如 15 张同角色图从 960 步试起，14 张画风图从 672 步试起。手动修改训练量或载入配置后保留原值，重新点击训练目标会重新应用推荐参数。训练前检查能发现完全重复的文件和整组相同的描述，不会自动删除图片。

采样与网络设置参考 [Musubi Tuner 的 Krea 2 训练说明](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/krea2.md) 和 [AI Toolkit 的动态时间偏移实现](https://github.com/ostris/ai-toolkit/blob/main/extensions_built_in/diffusion_models/krea2/krea2.py)。使用 Raw 训练，1024 分桶、Krea 2 自适应采样、Rank / Alpha 32 / 32、AdamW8bit。学习率默认 1e-4，画风为 8e-5。训练量是试训起点，建议固定种子和提示词比较中后期多个版本，选择能保留目标特征且能换场景的版本。

## 开发与测试

在本项目根目录用 Python 3.11 创建测试环境。以下测试使用临时目录，无需下载模型或连接 GPU。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r tests/requirements.txt
python -m unittest discover -s tests
bash tests/test_scripts.sh
```

`install.sh` 负责安装和更新，`start.sh` 负责启动。`webui/` 包含网页、接口和 Musubi 适配代码。`scripts/` 提供网络探测与模型下载。原始镜像的历史资料见 [部署手册](Musubi_Krea2_部署手册.md)。

训练台交互参考 [Lucian UX/UI Prompt](https://lucianlabs.dev/uxui-prompt/) 的分段导航、选项卡片、上传面板、表单反馈和对话框。
