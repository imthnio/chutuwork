# 出图工作台

在 Linux GPU 实例上安装 Next Trainer、Musubi 和中文训练台。上传图片，选「二次元人物单人」「二次元人物双人」「二次元人物3人-10人」或「笔触光影画风」预设，即可训练 LoRA、预览进度、下载成品和出图。图像与视频模型都支持中英文一键优化提示词；「GPT-SoVITS」语音工坊还支持 GPT-SoVITS、Qwen3-TTS、VoxCPM2 参考音频克隆配音与 RVC 自训练音色转换。

**首次运行一键命令会安装工作台，同一实例再次运行同一条命令就会更新。** 日常开机只需启动工作台。更新前请等训练、生成和文件传输结束。

## 在 AutoDL.Art 打开出图工作台

1. 新建带 **WebUI-6008** 按钮的应用实例，例如「ComfyUI 纯净版」。在该实例的 **JupyterLab → 终端** 运行下面的命令。

   ```bash
   curl -fsSL --connect-timeout 15 --max-time 120 https://raw.githubusercontent.com/imthnio/chutuwork/main/install.sh -o ~/krea2-install.sh && bash ~/krea2-install.sh --start
   ```

2. 等到终端显示 **出图工作台已就绪**，回到 **应用实例 → WebUI-6008**。可以关闭终端，6006 仍给 ComfyUI 使用。
3. 如果终端同时显示 **已配置实例开机自启**，以后这台实例开机后等服务启动，直接点 **WebUI-6008**。新租的实例需要各安装一次。

若 6008 已被其他程序占用，脚本会保留原程序并提示冲突。镜像未提供 6008 按钮时，安装脚本无法在平台页面添加按钮。GitHub 直连失败时可使用下方的镜像命令。

## 入口与模型识别

顶部「Krea 2」内可切换 LoRA 训练和图像生成。「Anima-Gem」独立安装，训练成品只供同类底模使用。从模型页进入「文件管理」时会先显示该模型的作品和 LoRA。点击标题旁的 Krea 2、Anima-Gem、MINIMAX-H3 或模型管理切换分类。

安装和补模型时会检查 Linux 挂载表、常见公盘、ComfyUI 模型目录和用户缓存，不依赖平台品牌。搜索限定名称、深度和数量，不扫全盘。Krea 2 检查文件大小和张量结构，Raw 与 Turbo 额外核对数据片段，分词器与 Anima 权重校验完整 SHA-256。新下载的 Krea 2 权重和分词器通过完整 SHA-256 校验后才会写入正式路径。已有文件会保留，校验失败时请先备份并移走对应文件再重试。其他目录可在安装和启动前设置 `KREA2_MODEL_ROOTS`，多个绝对路径用冒号分隔。平台未挂载或仅通过网页提供的模型需先挂载。

使用 `--with-models` 可在发现公盘后自动补齐 Krea 2 缺失的训练权重。无公盘时约需 36 GB 模型空间，另留环境和成品空间。默认不自动下载大模型。安装 Anima-Gem 时，顶部进度条显示当前文件的下载量、速度和预计剩余时间，校验和环境准备另计。

## 用文件名填写训练描述

Krea 2、Anima-Gem 和 MINIMAX-H3 的 LoRA 训练页都可勾选「用文件名自动填写新图描述」。默认关闭，浏览器分别记住每个模型的选择。勾选后再选图，`女生微笑.png` 会填入「女生微笑」，可逐张修改。切换开关不改已添加的图片。Krea 2 在上传时把触发词和描述一起保存，Anima-Gem 和 H3 在训练时合并。H3 仅对训练目标图生效，侧面和背面可以作为目标图。

## 用文字或人物设定图生成日漫视频

新实例运行安装脚本后，Anima-Gem 和 MINIMAX-H3 均为可选功能。点击「安装 Anima-Gem」才会准备 Anima 权重。H3 可以单独启用，两者可共用工作台的 ComfyUI 内核，无需启动镜像的 6006 服务。

1. 选择顶部「MINIMAX-H3」。首次使用时检查公盘，按页面提示启用或安装内核。请先阅读 [H3 模型许可](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE)。
2. 视频生成可选三种方式：只写分镜；上传 1–3 张人物设定图保持同一角色（Ref2VA）；或上传「首帧 / 尾帧」让画面从起点自然过渡到终点（FL2VA）。首帧和尾帧可以只填一张，也可以同时填写；使用首尾帧时会暂停人物设定图和参考视频，仍可叠加 H3 Ref2VA LoRA（限 2 GB）并在分镜里写入训练触发词。已有 Anima 或 Krea LoRA 时，先用原模型出图，再从工作台选图。
3. 描写场景、动作、运镜、对白与声音。有设定图时系统按顺序加入 `<Picture 1>` 等引用。日漫风格可取消。首次建议横屏预览、5 秒、20 步（`res_multistep` + `beta` 调度器；Comfy-Org 的 [H3 R2V 模板](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_r2v.json) 提示参考素材较多时 beta / normal 通常比 simple 更稳）。时长可输入 5–15 秒的小数，按每秒 24 帧、总帧数 17k+5 取最近值（最低 124 帧，与官方 5–15 秒发行范围一致）。高分辨率、长片、多图会增加显存占用和耗时。
4. 生成后在当前页预览，或在「文件管理」下载 MP4。视频保存在工作台运行目录的 `output_h3/`，LoRA 在 `output_h3_loras/`。参考图仅在任务期间暂存。参考生成可能改变细节，建议先做短片核对。

也可上传一段动作参考视频，建议 2–5 秒，支持 MP4、WebM 和 MOV，单个不超过 80 MB。按 24 fps 取样，最多取开头 124 帧且不超过生成帧数。临时视频保存在 `config/h3-refs/`，合计限 512 MB。点击「移除」会删除对应的临时视频。下次上传会清理超过 24 小时的临时视频，卸载 H3 时也会列出并清理。

### H3 首尾帧（FL2VA）

在「MINIMAX-H3 → 视频生成 → 首尾帧」分别选择首帧和尾帧，支持 JPG、PNG、WebP（单张前端会压到最长边 1920 并转成高质量 JPEG）。服务端复用 ComfyUI 原生 `MiniMaxH3ImageToVideo` 关键帧节点：首帧锚定在第 0 帧、尾帧锚定在最后一帧，由同一个 Ref2VA/FL2VA 联合视频音频模型在两者之间生成动作、运镜与环境音。只填首帧相当于图生视频，只填尾帧则由模型向前铺垫；两者都填时才会同时注入两个关键帧条件。首尾帧模式与人物设定图、参考视频互斥，提交时会给出明确校验提示，仍可启用 H3 LoRA、日漫风格、画幅、时长、分拍与音轨。移除首帧或尾帧后会自动恢复 Ref2VA 的设定图与参考视频输入。

### 一键优化提示词（中英文）

Krea 2「画面描述」、Anima-Gem「正向提示词」和 MINIMAX-H3「视频分镜」旁都有「一键优化提示词」按钮，离线规则引擎不依赖外部 LLM 或网络：

- **Krea 2**：中文会自动翻译成英文提示词，并默认补入「精致现代日系二次元插画」画风基线：轻盈通透的梦幻氛围、极细彩色线稿与暖红棕轮廓描边、平涂结合柔和半厚涂、清晰阴影切边与喷枪渐变、薄涂透明感、梦幻逆光与发光轮廓光、柔光溢散 Bloom、光晕、高光微爆光、明暗交界的暖粉次表面散射、低饱和淡雅色调、冷灰紫暗部与奶油暖金高光、浅景深、空气透视、圆形散景和漂浮光粒。用户明确写了水彩、油画、写实、黑白等其他画风时只补画质词，不强行覆盖。重复点击不会重复追加。
- **Anima-Gem**：把中文整理为 Anima / Danbooru 风格英文标签，处理发色、瞳色、表情、动作、服饰、场景、光线、构图与画质；颜色与服饰自动合并（如 `white dress`），保留 `@画师` 与 `(@画师:1.2)` 权重，去重并统一小写。词表未收录的中文会原样保留在末尾并在按钮下方提示，方便手动补充英文。
- **MINIMAX-H3**：中文保持中文、英文保持英文，保留原文并补齐缺失的镜头运动、光影层次、角色一致性、环境音和对白/字幕约束；已写过的维度不会重复追加。

三个按钮分别对应 `POST /api/prompt/optimize` 的 `krea`、`gem`、`h3` 目标，返回 `optimized`、`summary` 与未识别词列表，页面会用返回值替换对应输入框并触发原生 `input` 事件（因此 @艺术家补全、文本域自动增高都会同步更新）。

采用 [MiniMax H3 Ref2VA](https://github.com/MiniMax-AI/MiniMax-H3) 与 [ComfyUI R2V 工作流](https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_minimax_h3_r2v.json) 的基础采样配置。优先从 `H3_MODEL_DIR`、`sd-models/minimax-h3/` 和 AutoDL 公盘 `/.autodl/Comfy-Org/MiniMax-H3/` 读取以下 [Comfy-Org 权重](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main)，合计约 50.2 GiB。不会自动下载这些权重。没有公盘时需自行准备文件，启动前设置模型根目录。

```text
diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
vae/minimax_h3_video_vae_fp16.safetensors
vae/minimax_h3_audio_vae_fp32.safetensors
```

动画节奏默认「一拍三」。原片保持 24 fps，一拍二、三、四分别让每张画保留 2、3、4 帧，每秒换 12、8、6 张画，末尾不足一组时按原时长截断。分拍统一作用于角色、运镜和背景，音轨保持不变。选择分拍时会同时保存原片和分拍版，文件管理中可从原片另导出其他节奏。删除原片后，已经导出的版本仍然保留。

采样期间按步显示稀疏时间点的动画预览。早期细节会变化，可随时停止后修改分镜。首次启用时尝试下载并校验约 22 MB 的 [TAEH3 解码器](https://github.com/madebyollin/taehv)，下载失败时显示低清色块预览。

### H3 角色 LoRA 训练（实验性）

进入「MINIMAX-H3 → LoRA 训练」。默认的纯触发词模式上传同角色的 2–30 张目标图即可，可逐张写动作、表情和背景。选择参考图一致性模式时还需上传一张固定人设图。设定模型名和触发词，默认 384 分辨率、Rank 16、100 步、学习率 1e-4 短训；显存紧张时可先选 Rank 4，确认显存和成品后再调整。训练采用官方推荐的 Guidance Loss、AdamW8bit 和 48 块 CPU 交换，尽量降低 24 GB 显卡的显存压力。训练完成后从文件管理选择「用于视频」，在分镜中写触发词，按需附上角色图。此处采用 [Musubi 单帧 Ref2VA](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/minimax_h3_1f.md) 学习人物外观，尚未接入视频动作训练。

首次训练按需获取独立版本的 Musubi 脚本，共用 Krea 的 Python 环境。分词器与配置来自公盘的 `MiniMax/MiniMax-H3/{processor,text_encoder}` 或 `MiniMaxAI/MiniMax-H3/{processor,text_encoder}`，其他位置可设置 `H3_CONFIG_DIR` 指向包含这两个目录的根目录。训练临时目录随任务结束清理，默认 Rank 16 成品约 142 MiB（Rank 4 约 36 MiB）。模型与训练素材不会提交到 Git。

## GPT-SoVITS 语音工坊：GPT-SoVITS + Qwen3-TTS + VoxCPM2 + RVC

顶部「GPT-SoVITS」页签（原「语音工坊」）现在把四个开源语音引擎合并到一个工作台，共用同一套参考音频库、试听与成品历史：

1. **GPT-SoVITS v2（默认主引擎）**：bilibili 开源的少样本/零样本语音克隆项目，MIT 许可。上传一段清晰人声并输入文字，即可用参考音色生成中文、英文、日文、粤语、韩语等新语音。填写第一段参考的准确台词会进入文本提示模式，克隆相似度更高；留空则走无参考台词模式，也能直接合成。输出 32 kHz 单声道 WAV。
2. **Qwen3-TTS（可选引擎）**：阿里 Qwen 团队开源的语音合成模型，Apache-2.0 许可。Base 模型用约 3 秒参考音频即可克隆音色，支持中文、英文、日文、韩文、德文、法文、俄文、葡萄牙文、西班牙文、意大利文 10 种语言。默认 0.6B-Base（约 2.5 GB，省显存），可在页面切到 1.7B-Base（约 4.5 GB，首次选用时自动下载）。填写第一段参考的台词走 ICL 模式；留空只用声纹特征（x-vector）克隆。输出 24 kHz 单声道 WAV。
3. **VoxCPM2（可选引擎）**：OpenBMB 开源，Apache-2.0 许可。支持 30 种语言，按勾选顺序把多段参考合并为同一音色的提示（最多取前 45 秒），输出 48 kHz WAV。高级设置可调采样步数（4–30，默认 10）和 CFG（1–3，默认 2）。
4. **RVC 音色转换**：上传自己训练好的 RVC 模型 `.pth`（可选 `.index` 检索索引），选择一段已上传原声，把说话内容和语气转换成目标音色。适合把同一段台词替换成自己的虚拟形象/角色声线。

### 引擎对照

| 引擎 | 用途 | 参考音频 | 语言 | 输出 | 需下载权重 | 许可 |
| --- | --- | --- | --- | --- | --- | --- |
| GPT-SoVITS v2 | 零样本克隆 TTS（默认） | 只取勾选的第一段；建议 3–10 秒 | 中/英/日/粤/韩，可自动识别混合语种 | 32 kHz WAV | 约 1.8 GB（含 G2PW、NLTK、Open JTalk） | MIT |
| Qwen3-TTS 0.6B / 1.7B Base | 零样本克隆 TTS | 只取勾选的第一段；约 3 秒以上 | 中/英/日/韩/德/法/俄/葡/西/意 | 24 kHz WAV | 0.6B 约 2.5 GB；1.7B 约 4.5 GB（按需） | Apache-2.0 |
| VoxCPM2 | 零样本克隆 TTS | 多段按顺序拼接，最多前 45 秒 | 30 种 | 48 kHz WAV | 约 5 GB | Apache-2.0（代码与权重） |
| RVC | 自训练音色转换 | 任选一段原声 | 跟随原声 | 跟随模型，可重采样 | 约 370 MB HuBERT/RMVPE | MIT |

四个引擎分别装入 `extensions/audio-studio/{sovits,qwen,tts,rvc}` 下的独立虚拟环境，Python、PyTorch、Transformers 版本互不共享，也不会影响 Krea 2、Anima-Gem 或 MINIMAX-H3。

### 安装语音引擎

两种方式任选其一：

- **页面一键安装（推荐给已部署实例）**：更新并重启工作台后，进入「GPT-SoVITS」，点击「安装 / 补全语音引擎」。页面会显示安装进度和日志；安装期间不要同时运行其他任务。一键安装包括 ffmpeg、GPT-SoVITS v2 独立环境与约 1.8 GB 模型/词法资源、Qwen3-TTS 独立环境与 0.6B-Base 约 2.5 GB 权重、VoxCPM2 独立环境与约 5 GB 权重、RVC 独立环境及约 370 MB 推理资源，建议预留约 45 GB 可用磁盘空间和 NVIDIA 显卡。Qwen3-TTS 1.7B 不在一键安装内，首次选用时自动下载并校验。
- **安装脚本一并安装**：在实例终端执行原安装命令并加上 `--with-audio`，例如：

  ```bash
  curl -fsSL --connect-timeout 15 --max-time 120 https://raw.githubusercontent.com/imthnio/chutuwork/main/install.sh -o ~/krea2-install.sh && bash ~/krea2-install.sh --start --with-audio
  ```

  或已登录实例在仓库内执行：

  ```bash
  bash install.sh --no-self-update --with-audio
  ```

  已安装过语音引擎的实例，重启工作台后直接点页面「安装 / 补全语音引擎」即可补齐新引擎。也可在仓库内只补语音部分：`python webui/audio_setup.py . --skip-tts --skip-rvc`（需要 Web 环境可用的 Python），或只补 GPT-SoVITS 资源：`python webui/audio_setup.py . --sovits-assets-only`。

安装脚本沿用现有 PyPI / PyTorch / Hugging Face 镜像配置，权重下载会优先读取 `HF_ENDPOINT`（或 `config/download-sources.local.json`）。所有自动下载的权重和词法资源都固定上游版本并逐文件核验 SHA-256；下载失败会在多个 Hugging Face 端点之间回退。

- `AUDIO_STUDIO_DIR`：改变独立运行环境根目录（默认 `extensions/audio-studio`）。
- `AUDIO_DEVICE`：VoxCPM2 设备；`SOVITS_DEVICE`：GPT-SoVITS 设备；`QWEN_TTS_DEVICE`：Qwen3-TTS 设备。都默认 `auto`（有 CUDA 用 GPU，否则 CPU）。
- `VOXCPM_MODEL_DIR`：指向已有的可信 VoxCPM2 本地模型目录（只读复用，需自行核验来源）。
- `AUDIO_RVC_REPO_URL`、`AUDIO_SOVITS_REPO_URL`、`AUDIO_QWEN_REPO_URL`：分别指定三个代码仓库的镜像地址。
- 固定版本：VoxCPM `2.0.3`；RVC 推理代码提交 `81eed5e8f68b6bed1789f682fe78cdd324495afc`；GPT-SoVITS 提交 `6d51ffceafbf240145619af4c92408a6e54b7924`（v2 底模）；Qwen3-TTS 提交 `022e286b98fbec7e1e916cb940cdf532cd9f488e`（0.6B-Base 与 1.7B-Base）。

### 使用说明

1. **参考音频**：在「参考音频」点击或拖入音频，可一次选择多段。每段建议 3–10 秒、背景干净、只有目标说话人；支持 WAV、MP3、FLAC、M4A、OGG、OPUS、WebM、AAC，单段不超过 100 MB、10 分钟，最多保留 8 段，合计不超过 1 GB。GPT-SoVITS 与 Qwen3-TTS 只使用勾选的第一段作为参考；VoxCPM2 按勾选顺序合并多段；RVC 在「原声音频」里单独选择一段。
2. **GPT-SoVITS 克隆**：在「文字生成语音」把克隆引擎保持为「GPT-SoVITS v2」，勾选参考音频，填写「要说的文字」。可在「第一段参考音频说了什么」填第一段的准确台词，并选择目标语言与参考台词语言（默认自动识别）。高级设置可调语速（0.5–2）、温度（0.1–2，默认 1）、Top-K（默认 15）、重复惩罚（1–2，默认 1.35）和随机种子（-1 为每次随机）。点击「生成克隆语音」，首次会自动补全模型资源。
3. **Qwen3-TTS 克隆**：把克隆引擎切到「Qwen3-TTS」，选 0.6B 或 1.7B 规格与目标语言，同样只取第一段参考音频并输入台词。填写参考台词时走 ICL 模式；留空走 x-vector 模式。高级设置默认值是 Qwen 官方推荐：温度 0.9、Top-K 50、重复惩罚 1.05。选 1.7B 时首次会自动下载约 4.5 GB 权重；显存不足可切回 0.6B。
4. **VoxCPM2 克隆**：把克隆引擎切到「VoxCPM2」，勾选一段或多段参考，输入台词，按需调整采样步数与 CFG，再点击「生成克隆语音」。多段参考会整理为 16 kHz 单声道并拼成一段提示（最多前 45 秒），输出 48 kHz WAV。
5. **RVC 音色转换**：仅使用已获得授权的声音和来源可信的模型及检索索引。在「我的 RVC 音色库」上传自己训练好的 `.pth`（RVC v1/v2，单文件不超过 600 MB），同目录下会得到独立音色条目；需要检索索引时，先在「目标音色」选中该音色，再上传它的 `.index`。在「原声音频」选择要转换的已上传片段，在「目标音色」选择训练好的音色，按需调整变调（半音，同性别通常 0，跨性别可先试 ±12）、`index_rate`、`protect`、`rms_mix_rate`、`f0_method`、输出采样率和多说话人 ID，然后点击「转换为目标音色」。未提供 `.index` 时自动按 `index_rate=0` 运行。
6. 右侧「试听与成品」显示任务状态、进度与日志；历史成品会标注来源引擎（GPT-SoVITS 克隆、Qwen3-TTS 克隆、VoxCPM2 克隆或 RVC 音色转换），都保存为 WAV，可播放、下载、删除。关闭页面不会中断正在运行的任务；同一时间只运行一个语音任务，任务运行期间不允许修改参考音频或音色。

数据目录：上传的参考音频/原声在 `config/audio-refs/`，自训练 RVC 音色在 `audio_voices/<音色ID>/`（`model.pth`、可选 `index.index`、`voice.json`），语音成品在 `output_audio/`，独立运行环境与权重在 `extensions/audio-studio/`，均不进入 Git。接口集中在 `/api/audio/` 下（`status`、`refs`、`voices`、`tts`、`vc`、`install`、`stop`、`outputs`）；`POST /api/audio/tts` 通过 `engine` 字段选择 `sovits`、`qwen` 或 `voxcpm`（缺省为旧版兼容的 `voxcpm`）。自动化测试见 `tests/test_audio.py` 与 `tests/test_audio_engines.py`。

## 卸载模型与节省空间

在「文件管理 → 模型管理」选择对应模型，核对清单和预计释放空间，输入界面显示的完整确认词。默认保留个人 LoRA、训练资料和成品。勾选额外清理选项前先下载备份，删除无法撤销。任务或上传进行中会禁止卸载。

公盘和外部模型库不会被删除。Krea 2 和 Anima-Gem 通过链接共用 VAE 时，卸载会保留另一方仍在使用的原文件。共享硬链接不会计入预计释放量。Anima-Gem 和 H3 都不再使用时可一并移除工作台独立 ComfyUI 的 Python 环境。Krea 2 的 Musubi 环境可选移除，移除后需重新运行安装脚本。保留环境时，可直接在「运行环境」重新检查或下载 Krea 2 模型。

## 实例怎么选

- 建议使用 Ubuntu 22.04 或 24.04、NVIDIA 驱动 570 或更高，以及支持 CUDA 12.8 的 GPU。安装脚本使用 Python 3.11，分别为网页和训练器安装 PyTorch 2.8.0 和 2.11.0。
- 显存建议至少 24 GB。小于 30000 MiB 时自动启用动态 FP8 和显存块交换。如果显存吃紧，先将训练分辨率调到 768 或 512。
- 自行下载模型建议预留 100 GB 以上空间。脚本优先复用现有模型目录和 AutoDL 公共模型。第一次安装会在可写的 `/root/autodl-tmp`、`/workspace` 和 `/data` 中选择可用空间最多的目录，也可用 `KREA2_DATA_DIR` 指定。没有可用数据盘时使用用户主目录。

## 安装与更新

在实例的终端执行。使用有权限管理实例的账号，先确认代码来源可信。已安装的实例需要更新时也使用这条命令。

```bash
curl -fsSL --connect-timeout 15 --max-time 120 https://raw.githubusercontent.com/imthnio/chutuwork/main/install.sh -o ~/krea2-install.sh && bash ~/krea2-install.sh --start
```

如果实例无法直连 GitHub，可以在能连接 GitHub 的电脑上下载仓库后上传到实例，再在仓库内执行以下命令。脚本会探测 GitHub、PyPI、PyTorch 和模型下载源，必要时使用第三方镜像。使用镜像前请确认自己信任相应服务。

```bash
bash install.sh --no-self-update --start
```

也可直接使用镜像下载引导脚本。

```bash
curl -fSL --connect-timeout 15 --max-time 120 https://gh-proxy.com/https://raw.githubusercontent.com/imthnio/chutuwork/main/install.sh -o ~/krea2-install.sh && bash ~/krea2-install.sh --start
```

已安装的实例也可以执行 `bash ~/krea2xunlian/install.sh --start`。安装器优先从 GitHub 拉取 main，直连失败时尝试镜像。环境检查通过后进入「快速更新模式」，同步网页、后端和启动脚本，保留模型、训练图片、LoRA、成品和个人配置。旧版音频包与 PyTorch 不匹配时会单独修正。环境不完整时会尝试修复依赖。

若无法拉取、代码仓库有本地修改、分支不同或无法快进合并，脚本会停止更新。发现后台任务时请等任务结束后再次运行。更新成功后刷新网页，在「运行环境 → 模型检查与下载」核对当前运行版本和终端显示的提交号。只想启动已安装的版本，可运行 `bash ~/start_lora_next.sh`。

| 可选参数 | 作用 |
| --- | --- |
| `--with-models` | 检查并补齐训练所需模型 |
| `--with-audio` | 同时安装「GPT-SoVITS」语音工坊独立环境（GPT-SoVITS + Qwen3-TTS 0.6B + VoxCPM2 克隆 TTS + RVC 音色转换） |
| `--start` | 安装后启动服务。发现现有后台任务时保留原服务，等任务结束后可再次运行 |
| `--no-self-update` | 使用当前仓库的代码，跳过本项目的在线更新 |
| `--update-upstream` | 快速更新时同步上游 Next Trainer |
| `--force-reinstall` | 重新执行完整环境安装 |

### 让下次安装更快

- 同一实例开机后先访问工作台。需要更新才再次运行安装命令。有可用的私有克隆或私有镜像时，可复用已经安装的环境。确认数据目录和软链接目标也能随实例保留，留意服务商的存储费。不要公开含个人数据、密钥或账户信息的镜像。
- [AutoDL.Art 公盘](https://autodl.art/docs/app_model/) 有对应文件时，Krea 2 可复用 Raw、Turbo、编码器、VAE 和分词器。Anima 可以复用 `circlestone-labs/Anima/split_files/` 下的编码器和 VAE。Anima Preview 无法替代 Anima-Gem 底模。
- 私有盘挂载后可把已校验的 `Anima-Gem-2.9B-v3.safetensors` 放在 `~/autodl-fs/krea2-cache/anima/`、`/workspace/krea2-cache/anima/` 或 `/data/krea2-cache/anima/`。工作台安装时自动找这些目录。其他路径可在启动工作台前设置 `GEM_MODEL_DIR`，或把已有文件软链接到 `~/lora-scripts-next/sd-models/anima/`。设置目录本身不会创建持久存储。
- GitHub 线路并行取样，训练项目只取所需提交。Anima 文件支持分段续传。Linux x86_64、Python 3.11 和 CUDA 12.8 组合可用 aria2 分段下载官方 PyTorch 包，校验 SHA-256 后保存在 `~/.cache/krea2-wheels`，约占 1.8 GB。失败时回退到常规安装。用 `KREA2_FAST_TORCH=0` 关闭。保留 uv 缓存有利于不同环境复用依赖。
- 安装器显示的整机网速包含其他任务。并行下载时请参考各文件的完成量与速度。AutoDL 的旧学术加速脚本默认不加载。

## 可选安装 Anima-Gem 2.9B v3

按上方命令启动工作台。在顶部选 **Anima-Gem**，点击 **安装 Anima-Gem** 或 **暂不安装**。跳过时不会下载 Anima 权重或另外安装 ComfyUI。以后随时可以回到这个标签页。直接进入此页可在工作台地址末尾加 `/#anima`。

**已有实例升级**时，等任务结束后重新运行顶部安装命令，再到 Anima-Gem 页点击「安装 Anima-Gem」。出图和 LoRA 训练共用新版底模。若编码器、VAE 和 SnapRef 已通过校验，只需补齐约 5.84 GB 的底模。旧版底模、LoRA 和成品图都会保留。

[自动同步任务](https://github.com/imthnio/chutuwork/actions/workflows/anima-gem.yml) 每天检查上游 2.9B 单文件正式版，支持整数和小数版本号。只有版本更高、张量结构与 v3 一致且测试通过，才会更新 `main` 的权重信息、工作流、界面和文档。实例仍按需安装，下载后校验完整 SHA-256。

| 想做什么 | 操作 |
| --- | --- |
| 文生图 | 选一个示例，调整提示词和画幅，点击「生成图片」。默认 28 步、CFG 4.0（模型卡推荐 3.5–5.0）、Euler 和 sgm_uniform。 |
| 用 SnapRef v3 参考角色和画风 | 在「参考图生成」上传一张角色图，参考方式默认 `SnapRef v3`。角色与画风模式下提示词只写场景；Strength 默认 1.00，可调 0–2.00。不用先训练 LoRA。 |
| 传统人设图重绘 | 在「参考图生成」上传图片后把「参考方式」切到 `传统重绘`。多视图设定稿可拖框截取单个人物。30% 更接近原图，70% 变化更大，画幅不符时会居中裁剪。 |
| 训练角色或画风 | 点「训练 LoRA」，选择 1 至 80 张同一主题的图片，填写模型名和触发词，点「开始训练」。每张图共用触发词；默认 768 像素、240 步、Rank 8、学习率 1e-4，显存吃紧可改 512 像素。步数应随素材和实际效果调整。 |
| 使用成品 | 点「用于出图」，在正向提示词中加入训练触发词。可调整 LoRA 强度并与参考图一起使用。点「下载」保存权重。 |

SnapRef v3 用参考适配器把参考图的角色与画风带入新场景，不需要训练 LoRA。传统重绘则把参考图通过 VAE 编码后按百分比重绘，不能保证换姿势后仍精确还原身份。Krea 2 的 LoRA 继续在「图像生成」使用。两种模型的结构不同，LoRA 无法直接互用。这里的训练使用 ComfyUI 原生 TrainLoraNode 和 40 层 Anima-Gem，不会改写专业版训练引擎。建议使用支持 BF16 的 24 GB NVIDIA 显卡。训练期间避免同时在独立 ComfyUI 或专业版中运行 GPU 任务。

### 模型与数据

安装会核对文件大小和 SHA-256，优先使用已有模型、ComfyUI 目录和公盘。缺少文件时从 [Anima-Gem](https://huggingface.co/zamay/Anima-Gem-2.9B) 和 [Anima](https://huggingface.co/circlestone-labs/Anima) 下载。请先阅读[模型许可](https://huggingface.co/zamay/Anima-Gem-2.9B/blob/main/LICENSE.md)。三份底模权重共约 7.3 GB，另加约 764 MB 的 SnapRef v3 参考适配器，都不随代码分发。

- 已下载时可把 `Anima-Gem-2.9B-v3.safetensors`、`qwen_3_06b_base.safetensors` 和 `qwen_image_vae.safetensors` 放入 Next Trainer 的 `sd-models/anima/` 再点击安装。托管目录为 `sd-models/anima-gem/`。同名但校验失败的原文件不会被替换。
- SnapRef v3 适配器 `snapref_v3.safetensors`（763,737,160 字节，SHA-256 `bb386052…bbc655`）由安装器从 [0ppxnhximxr/snapref-v3](https://huggingface.co/0ppxnhximxr/snapref-v3) 下载到 `sd-models/anima-gem/loras/`，也支持 `HF_ENDPOINT` 和分段续传。已有 ComfyUI 的 `models/loras/` 或 Next Trainer 目录下已有校验通过的同名文件时会直接复用。权重适用 CircleStone Labs 非商业许可，详见模型卡。
- 支持已有 ComfyUI，可用 `GEM_COMFY` 和 `GEM_PYTHON` 指定受信任的源码目录和对应 Python。找不到兼容版本时在 `extensions/gem-comfy` 安装独立内核和虚拟环境，另预留约 15 GB。不会为内核新开网页端口。
- LoRA 存放在 Next Trainer 的 `output_anima_loras/`，图片存放在所用 ComfyUI 的 `output/Anima-Gem/`。当前结果在出图页预览，完整历史在「文件管理」中查看、重命名、批量下载或删除。PNG 带提示词和生成参数，复用参考图时需重新选择图片。上传图片会在浏览器缩小至最长边 1600 像素，任务完成后删除临时输入，未提交的上传会在下次上传时清理超过 24 小时的文件。释放实例前请下载成品。

### 用 @艺术家名换画风

默认值是参考 [Anima-Gem 模型卡](https://huggingface.co/zamay/Anima-Gem-2.9B) 与 [Anima 官方提示词说明](https://huggingface.co/circlestone-labs/Anima) 设定的：步数 28、CFG 4.0、Euler + sgm_uniform、1344×768 横图；勾选「自动补齐画质」时会在最前面补上 `masterpiece, best quality, score_7, safe, anime illustration, delicate thin lineart, fine lines, clean anime coloring, natural lighting`，负向词包含 `score_1, score_2, score_3, artist name, chromatic aberration` 以及防草图、厚描边、3D/写实的词。想改提示词或负向词时直接在页面编辑；只有换自己的风格才需要取消勾选。

Anima 模型使用 Danbooru 风格的画师标签：画师名字前面必须带 `@` 才会明显改变画风，漏掉 `@` 效果会很弱。按官方写法使用小写字母，并把下划线换成空格，例如 `@ebifurya`、`@hammer (sunset beach)`。建议同时只写 1–2 位画师，写 3 位以上风格容易互相冲淡。

在「Anima-Gem → 图像生成」的正向提示词里直接输入 `@` 会弹出候选菜单，用方向键加回车（或点击）即可插入；也可以点「@ 艺术家画风」展开面板，搜索内置的 500 个常用画师。提示词下方会列出已识别的艺术家：

- 下拉选择权重会写成 `(@画师名:1.2)` 这样的权重标签，选回 1.0 恢复普通写法，点 `×` 从提示词移除。建议权重从 0.7–1.2 试起，太高会把画风糊到整个画面。
- 列表里没有的画师可直接手写 `@你的画师名`（在候选菜单里也会出现「使用自定义标签」），下划线和大小写会在生成前自动规范成小写空格写法。
- 画师标签必须带 `@`，且与「自动补齐画质词」不冲突：提交时画质词补在最前面，后面跟着你写的 `@画师名` 和画面描述。生成的 PNG 会保存完整提示词，可在文件管理中「复用参数」或「查看提示词」。

### 用 SnapRef v3 参考角色和画风（不用训练 LoRA）

Anima-Gem 的「参考图生成」默认使用 SnapRef v3。它是一组参考适配器权重，不是普通 LoRA，也不需要先训练：上传一张参考图，就能把图中的角色、服装和画风带到新的姿势、表情、场景和光线里。适配器由工作台内置的 SnapRef 运行时在采样时挂到模型上，随 Anima-Gem 一起安装。

1. 在「图像生成」左侧「参考图生成」上传参考图；多视图设定稿可先在画布上拖框，只取框内的人物。不想要参考时点「移除参考图」恢复普通文生图。
2. 「参考方式」保持 `SnapRef v3 · 角色与画风参考`；想用原来的 VAE 图生图，可切换到 `传统重绘`，那时才使用「重绘强度」百分比。
3. 选「参考模式」：
   - **角色与画风**（默认，`cs`）：角色、服装和画风都取自参考图。提示词只写场景、动作、表情、构图和光线，例如 `masterpiece, best quality, score_7, safe, 1girl, solo, sitting at a cafe table, holding a cup, smile, window, daylight`。不要重复写参考图的发色、瞳色和衣服。
   - **仅角色**（`char`）：只取角色，画风由底模和提示词决定；可在提示词里用 `@画师名` 或画风词。
   - **仅画风**（`style`）：只取线条、上色、光影和配色；提示词里要写清新角色和场景，参考图里的人物不会带入。建议 Strength 从 1.00 往下试（例如 0.35–0.8）。
4. 调「参考强度 Strength」：线性刻度，`1.00` 是训练默认值，`0` 相当于不用这张参考，范围 `0–2.00`，步进 `0.05`。想更贴近参考图的角色或细节就往上调，想更听从提示词就往下调；仅画风模式高于 1.00 时可能把参考图的人物也带进来。固定种子多生成几张，更容易比较不同强度。
5. 「SnapRef 进阶设置 → 细节还原 Fidelity」默认 `1.00`，保留参考图全部细节；调低会让画面更听从提示词，适合换动作、服装或构图时。范围 `0–1.00`。
6. 「添加第二张参考图」：同一角色的另一视角或另一套服装可放第二张，每张都有自己的 Strength。「双人模式」勾选后两张图各代表一位不同角色（最多两位；提示词写 `2girls`、`2boys` 或 `1girl, 1boy` 等人物标签和场景，不写外貌）。仅画风模式不启用双人；此时第二张可放同一画师的另一张画，作为画风的补充参考。
7. 采样：至少有一张参考图 Strength 大于 0 且使用 SnapRef 时，按官方 v3 模型卡推荐的 `Euler + simple` 调度；建议 CFG 4.5、28 步、Strength 1.0、Fidelity 1.0。页面保留你的步数和 CFG（默认 4.0，可手动改 4.5）。勾选「自动补齐画质词」时，角色与画风 / 仅画风参考在启用状态下只补 `masterpiece, best quality, score_7, safe,`，不会再用通用上色词盖住参考画风；仅角色、未启用参考或传统重绘保持原有完整画质词。

参考图仍由浏览器缩到最长边 1600 像素后上传，任务结束即删除临时文件。生成 PNG 会记录 `SnapRef v3`、参考模式、两个强度、Fidelity、双人开关和实际参考张数，文件管理中「复用参数」可恢复这些数值，但参考图本身需要重新上传。选择普通 Anima LoRA 时仍会先加载 LoRA 再应用参考适配器，建议从默认 LoRA 强度 0.65 试起，角色特征互相干扰时分别单独使用。

运行时来自 [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef) 的 `comfyui_nodes/snapref/`（Apache-2.0，固定提交原样内置在 `webui/snapref_runtime/`，不依赖实例另装自定义节点）；权重来自 [0ppxnhximxr/snapref-v3](https://huggingface.co/0ppxnhximxr/snapref-v3)，适用 CircleStone Labs 非商业许可。上游在 Anima base v1.0 上训练和评测；在 Anima-Gem 2.9B 上，运行时会自动把 28 层适配器映射到 40 层模型，实际还原度建议用自己的种子、提示词和强度核对。传统重绘、文生图与 LoRA 训练保持原样。

## 更换云实例

未安装的实例需先运行安装命令。脚本识别 GPU、显存、可写数据盘、下载源和常见平台标记。优先保留已配置的模型目录，端口占用时检查原服务和任务。平台的公网域名、外网端口及安全组由服务商控制，需查看本次实例控制台。

- **晨涧云** 默认保留 JupyterLab 和 ComfyUI 的 8000/8001，工作台监听本机。未设置代理时会测试晨涧云的学术加速，可用 `KREA2_MORNAI_PROXY=0` 关闭。SSH 隧道见下方。可选公网入口见下一节。
- **AutoDL** 检测到平台标记且未指定端口和监听地址时使用本机 6008，专业版和监控为 16007、16008。需镜像支持相应入口。用 `KREA2_AUTODL=0` 可退出此模式。
- **RunPod、Vast.ai 和一般 Linux** 默认 6006、6007、6008。请通过受保护的访问入口连接。没有平台标记时按通用 Linux 处理。

### 晨涧云可选 HTTPS 入口

仅适用于由 Supervisor 管理的晨涧云 Ubuntu ComfyUI 原版容器。先启动工作台并保持运行，给 ComfyUI 设置独立密码，确认没有出图任务。在 SSH 终端运行下方命令，输入控制台中 8001 对应的实际公网信息。

```bash
read -r -p '公网主机名 ' HOST
read -r -p '8001 对应的外网端口 ' PORT
bash ~/krea2xunlian/scripts/mornai_https.sh "$HOST" "$PORT" --preview
# 确认需要启用时执行，会备份 ComfyUI 的 Supervisor 配置并短暂重启它
bash ~/krea2xunlian/scripts/mornai_https.sh "$HOST" "$PORT" --enable
```

脚本将同一个端口的 HTTPS 请求转发至本机 6006，HTTP 请求继续交给原来的 ComfyUI，JupyterLab 保持不变。仅在 HTTPS 下使用工作台账号。随机密码保存在 `/opt/krea-gateway/studio-password`，由 root 读取。自签名证书有效期 90 天，首次访问请通过 SSH 核对指纹，指纹不一致请勿输入密码。若有受信任的域名和证书，优先使用平台提供的 HTTPS。原 ComfyUI 的 HTTP 未加密，可通过 SSH 隧道访问。恢复前停止网关，将 `/opt/krea-gateway/comfyui.conf.bak` 复制回 `/etc/supervisor/conf.d/mornai-service-comfyui.conf`，移出 `krea-gateway.conf` 后用 `supervisorctl reread` 和 `supervisorctl update` 应用。


## 启动与访问

```bash
bash ~/start_lora_next.sh
```

脚本检测到 AutoDL 标记时，训练台使用实例本机 6008，兼容原有的 SSH 转发端口 16006，专业版和监控使用 16007 和 16008。安装命令加上 `--start` 会在后台启动并检查网页。若镜像的 `/init/bin/customer.cmd.sh` 调用 `/etc/autodl.sh`，脚本会在后者添加一条后台启动命令，修改现有文件前先在旁边备份。日志见 `~/.lora-next/logs/easy_ui.log`。手动设置端口、监听地址或 `KREA2_AUTODL=0` 时按自定义配置前台启动，不添加开机命令。

其他平台默认出图工作台使用 6006，专业版使用 6007，监控使用 6008。默认端口被其他程序占用时，自动尝试 16006、16007、16008，以终端实际输出为准。手动指定的端口冲突时会提示更换。云平台需要为实际端口配置访问入口。专业版链接在平台按域名映射端口时需从平台另行打开。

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
4. 在「文件管理」中下载、重命名或删除文件。重复训练同一项目时新模型会自动加后缀。出图可使用自训或上传的 LoRA，单个上传文件不超过 2 GB。一次最多出 20 张，按种子逐张生成。Krea 2 出图默认首轮 `1024×576`、`Euler / Simple`、Turbo `8 步 / CFG 1.0`（无 Turbo 时 Raw `28 步 / CFG 5.5`），并默认开启 `Lanczos 1.5×` 放大与二次采样精修（Turbo `10 步，从第 6 步开始`；Raw `25 步，从第 15 步开始`），最终输出 `1536×864`。展开「高级采样与高清放大设置」可开关放大、调整倍率或覆盖步数与 CFG。

上传图片或 LoRA、补齐底模、下载成品或图片时，右下角的「传输任务」会显示进度、速度和预计剩余时间。点击标题可收起列表。切换训练、生成和文件管理页面时，传输会继续。浏览器上传和下载时请保持原网页打开，避免刷新、关闭或让设备休眠。上传每 2 MiB 由训练机确认一次，进度按已收到的字节数计算，收齐后单独显示校验状态。短时断线最多自动重试 5 次，单文件下载从中断的分块继续，临时 ZIP 需整包重试。底模按当前文件显示进度，全部剩余时间还会计入后续缺失文件的估计大小。速度不稳定或总大小未知时，暂不显示倒计时。

默认工作目录为 `~/lora-scripts-next`。若使用 `LORA_NEXT_ROOT`，安装和启动时应设置相同的值。训练图片和缓存位于 `data/krea2_easy`，自训成品位于 `output`，手动上传的 LoRA 位于 `loras_uploaded`，生成图片位于 `output_images`。关闭或退租实例前请另行备份这些数据。

### 人物特征与训练提示词

在「训练图片」填写触发词，展开「人物特征与训练提示词」。输入性别、年龄、类型、脸型、气质、人物特征或自定义描述后，自动合并全局描述与每张图下的独立提示词。可手动修改全局描述。训练前看缩略图下的合并结果，点击「参数方案」保存设置。

- 固定特征希望由触发词唤起。比如把「蓝色眼睛」设为固定，合并时会从全局和逐图描述中省略完整匹配的词组。词组用逗号或顿号分隔，长句中的部分文字不会自动删除。
- 可变特征会明确写入描述。所有图共有的内容可填在这里，有变化的服装、表情和动作请分图写，例如「正面全身、自然站立」和「侧面特写、微笑」。年龄和还原度仍取决于训练素材。
- 开启后，训练时在项目下生成 `training_captions.jsonl` 交给 Musubi。保留图片原有的 `.txt`，取消合并即可沿用原标注。
- 勾选「训练中生成测试图」，每行一个场景，最多 6 个，自动加入触发词。同一个种子跨轮复用。间隔留空或填 0 跟随保存频率，种子留空跟随训练种子。默认使用 Raw，允许显存块交换。进阶参数里的 Turbo 开关也会启用定期测试，需要 Turbo 底模和零块交换。每个场景都会增加耗时，建议先试 1 个。可在「训练概览」下方查看本项目最近 48 张测试图，原图保存在 `output/sample`。

### 查看生成图片的提示词

在「生成画廊」或「文件管理 → 生成图片」点击图片下的「查看提示词」，可查看并复制这张图实际使用的完整提示词，包括自动添加的 LoRA 触发词和参考描述。弹窗同时显示已记录的随机种子、参考图描述和反向提示词。

记录保存在 `output_images` 内与图片对应的隐藏文件 `.图片文件名.prompt.json` 中。用训练台重命名、删除或退租清理时会一起处理。下载原图和 ZIP 不含记录，备份整个目录时请保留隐藏文件。未保存记录的旧图无法准确还原提示词。

### 参考图生成

在「图像生成」点击上传、拖放或粘贴一张参考图。勾选姿势、构图、镜头、表情、服装、背景或画风，再添加人物和画风 LoRA、补充描述。移除参考图后恢复普通文生图。

- **换成自己的角色**时保留默认的「人物与提示词优先」，先只勾选姿势、构图和镜头。填写人物外貌、表情、服装及场景，再从 50% 参考强度试起。想更贴近原构图可试 75%。默认强度已从 75% 调为 50%。
- **自训 LoRA 触发词**会从本机训练记录中按输出文件名匹配，包括中间轮次。可修改或清空。模型改名、记录缺失或同名记录有歧义时，请核对训练标注并手动填写。文件名和触发词可以不同。
- **普通参考**使用实例内的 Qwen3-VL 提取英文描述。**深度参考**还将参考图居中裁切至输出画幅，通过 VAE 编码并参与采样。建议先选与原图接近的画幅。现在无论参考强度多少，都按设定步数重绘，默认 Turbo 8 步 / CFG 1.0、Raw 28 步 / CFG 5.5（`Euler / Simple`，默认首轮 `1024×576` 后 `Lanczos 1.5×` 放大并二次采样至 `1536×864`）。同批图片复用提示词编码。
- 开启优先模式并填写描述或启用 LoRA 时，系统会根据常见中英文关键词跳过已有指令的类别，并过滤可能冲突的参考短语。深度参考使用降低细节的灰度图引导大体布局，减少脸、发色和衣着的影响。关闭优先模式或没有指定目标时，深度参考使用完整彩图，高强度可能接近原图。
- 在生成按钮下展开「本次实际提示词与采样设置」可核对触发词、提取项和最终描述。关键词和视觉分析可能遗漏冲突，无法精确锁定姿势或局部。想完全避开某项参考内容时，取消对应勾选并使用普通参考。
- 参考图最多 30 MB，浏览器按最长边 2048 像素转成 JPEG，任务结束后自动清理实例上的临时参考图。需要包含视觉权重的 Qwen3-VL-4B，分析和出图分阶段加载模型，首次执行可能较慢。

### 设定图、训练进度和批量管理

- 在「训练图片」选择「角色设定图智能拆分」。浏览器按色块、轮廓和肤色找出候选区域，检查尺寸和清晰度。浅色背景、分隔清晰的设定图效果较好。请检查相邻人物、背影、浅色头发及独立物件，可拖动补框或点「重框」。只有确认勾选的区域才会按原像素导出 PNG 并上传。
- 训练开始更新权重后，训练概览会按平均步速估算剩余时间。点击「本轮结束后保存并停止」并确认，当前轮跑完后会保存最终模型，非定期保存轮也有效。最后一轮自动保存。若 Musubi 版本不支持该功能，按钮会隐藏。
- 在「图像生成」添加多个人物和画风，逐项选用兼容 Krea 2 的 LoRA、设置强度和可选触发词。人物可从 0.8、画风从 0.5 试起。所有模型影响整张图，可能混合角色特征，建议写清各自的位置、服装和动作。
- 训练图可多选删除，对应的描述和特征缓存一并移除。生成图片可多选下载原图 ZIP 或删除。「文件管理」分开列出训练成品和上传的 LoRA。

### 退租前清理

先下载要保留的文件，结束任务，再到「文件管理 → 退租前清理」查看清单，输入「清除隐私」并确认。此处清理 Krea 2 的全部训练项目、上传模型、生成图片、训练历史和保存的方案，也包括共用 `output` 目录里的权重、续训状态和图片。Anima-Gem 和 H3 的个人文件请在模型管理中分别核对卸载清单。语音工坊的参考音频、音色模型、索引和成品（含台词）须在语音工坊中分别移除。外部 ComfyUI 目录中的图片需单独处理。Krea 2 的退租清理保留底模、分词器和运行环境。此操作不提供撤销，不处理其他应用目录、平台快照或本机备份，也不保证磁盘数据无法恢复。

## 二次元训练目标与 Krea 2 默认参数

训练目标只保留四类，真人、宠物、商品物件等非二次元目标不再提供：

| 训练目标 | 适用素材 | 默认学习率 | 默认 Rank / Alpha | 单图重复上限 | 轮数上限 | 目标更新步数 | 默认保存间隔 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 二次元人物单人 | 同一位二次元角色的不同姿势、表情、服装；优先单人图 | `1e-4` | `32 / 32` | 4 | 16 | 约 1200 | 总轮数 ÷ 4 |
| 二次元人物双人 | 同一组两位二次元角色，既有同框图也有各自清晰单人图 | `9e-5` | `48 / 48` | 5 | 20 | 约 1400 | 总轮数 ÷ 4 |
| 二次元人物3人-10人 | 3–10 位角色的群像或系列图，尽量覆盖每位角色的清晰镜头 | `8e-5` | `64 / 64` | 5 | 20 | 约 1600 | 总轮数 ÷ 4 |
| 笔触光影画风 | 同一位画师的多张图：人物、动作、场景多样，但笔触、线条、上色、光影统一 | `1e-4` | `64 / 64` | 8 | 24 | 约 1800 | 总轮数 ÷ 4 |

调整依据：Musubi 官方 Krea 2 文档确认默认全部 264 个 Linear 层、Rank / Alpha 32 / 32、`krea2_shift` 时间步和 AdamW8bit 是可靠起点；Krea 2 官方训练说明建议画风/概念 LoRA 用较低学习率配更多步数、角色 LoRA 用较高学习率配较少步数并随数据量提高 Rank。社区在 Flux / Krea 2 画风 LoRA 的常见经验是：单人角色 Rank 32 足够；多人同框要提升容量并降低学习率减少身份串扰；画风 LoRA 想要「出图高度相似」需要更高 Rank（64）、更多曝光（单图最多 8 次、最多 24 轮、约 1800 步）和全程一致的专属触发词。多人物并非简单把步数堆高——若素材里每位角色覆盖不均，先补素材，再把学习率降回 `8e-5` 以下。所有数值都是试训起点，不构成效果保证；训练前检查与保存间隔便于对比中后期多个版本。

预设按图片数自动分配轮数和重复次数，让不同规模的数据集都接近目标更新步数。单卡、每批 1 张、梯度累积为 1 时，更新步数 = 图片数 × 单图重复次数 × 轮数。例如 14 张图时：单人 4 次重复 × 16 轮 = 896 步；双人 5 × 20 = 1400 步；3–10 人 5 × 20 = 1400 步；笔触光影画风 6 × 21 = 1764 步。100 张单人图自动降到 1 次重复 × 12 轮 = 1200 步。手动修改训练量或载入配置后保留原值，重新点击训练目标会重新应用推荐参数。

**笔触光影画风怎么写**：给画师起一个专属触发词，例如 `my_artist_style`。每张图描述只写「谁在做什么、在哪里、什么时间」，不要写线条、笔触、平涂、厚涂、逆光、Bloom、色调等画风词；让所有画风特征都只和触发词一起出现。出图时同时写触发词并使用该画风 LoRA，建议强度从 `0.8–1.0` 试起。训练前检查会提醒填写触发词，并在整组描述完全相同时给出画风专用建议。Krea 2 的「一键优化提示词」内置了对应的默认画风基线（极细彩色线稿、暖红棕轮廓、平涂结合柔和半厚涂、梦幻逆光、柔光溢散、暖粉次表面散射、低饱和冷灰紫暗部与奶油暖金高光、浅景深圆形散景与漂浮光粒）。

选中「笔触光影画风」后，训练面板会自动从「人物特征与训练提示词」切换为 **「画风绑定与训练提示词」**：性别、年龄、脸型、人物特征、可变人物特征等控件隐藏，替换为「统一把画风触发词绑定到每张训练图的描述」「画风锚点提示词」「从训练描述中略去的画风词」。绑定默认开启，训练时会把触发词与画风锚点提示词合并到每张图的最终描述；若原描述混入厚涂、逆光等画风词，可按逗号或顿号填入排除项，只从训练合并结果中略去，不改动原始图片或 `.txt`。切回人物目标时恢复原人物控件，两套输入互不污染；保存的参数方案与训练历史也会按所选目标恢复对应字段。后端 `TrainPayload` 对 `preset="style"` 同样只读取画风绑定字段，即使旧配置或直接 API 调用残留人物特征也不会写入画风训练描述。

「画风锚点提示词」默认预填一段完整的现代日系梦幻画风描述（`studio.js` 的 `DEFAULT_STYLE_ANCHOR_PROMPT` 与页面初始值一致）：Modern Japanese anime illustration style，极细彩色线稿与暖红棕轮廓、平涂结合柔和半厚涂、清晰阴影切边与平滑喷枪渐变、薄涂透明感、梦幻逆光与发光轮廓光、明显 Bloom / halation / 高光溢散、暖粉次表面散射、低饱和淡雅色调、冷灰紫暗部对奶油暖金高光、浅景深、虚化空气感背景、圆形散景与漂浮光粒。该文本会与触发词一起合并进每张训练图的最终描述；可自行修改或清空，清空后只使用触发词。恢复默认参数或载入人物参数方案时，画风锚点会回到这份预填值。

训练使用 Raw 底模，1024 分桶、Krea 2 自适应时间步、AdamW8bit、constant 调度。训练前检查能发现完全重复的文件和整组相同的描述，不会自动删除图片。

## 文件管理：上传 LoRA 与统一预览

Krea 2、Anima-Gem、MINIMAX-H3 三个文件分类的 LoRA 区域右上角都有「上传 LoRA」按钮：Krea 2 写入 `loras_uploaded/`，Anima-Gem 写入 `output_anima_loras/`，MINIMAX-H3 写入 `output_h3_loras/`。支持多选、单个最大 2 GB 的 `.safetensors`，沿用分块断点传输与 safetensors 完整性校验，同名文件会明确报冲突；上传完成后对应列表自动刷新，可直接用于出图/视频。

文件管理使用统一的大图/视频预览对话框 `#mediaPreview`：Krea 2 与 Anima-Gem 图片、H3 原始视频和分拍视频都可点击缩略图打开。图片缩略图改为 `object-fit: contain` 的 4:3 画框，不再把 16:9 或竖图裁掉；大图按视口等比缩放完整显示。视频列表不再内嵌五个抢焦点的小播放器，而是显示带玻璃播放按钮的静音缩略图，点击后在同一个对话框里播放并支持原生控件、Esc/遮罩关闭和下载原文件。关闭预览会暂停并释放视频源，键盘焦点回到触发按钮。

## 界面设计：Atelier Grid

网页表现层已重写为「Atelier Grid」编辑画室风格：中性纸面、严格网格、大字号标题、细线分隔与克制的创意粉强调色。设计与令牌来源：

- **UI/UX Pro Max**（上游 `nextlevelbuilder/ui-ux-pro-max-skill`，核对提交 `379cf5c`）：产品分类定位为 Generative Art Platform；选定唯一主风格 **Minimalism & Swiss Style**；采用「Neutral canvas + creative pink」配色（`#18181B` 主色、`#EC4899` 强调、`#FAFAFA` 画布、`#FFFFFF` 卡片、`#09090B` 前景、`#E4E4E7` 边框、`#DC2626` 危险）；中文补齐检索选用 Noto Sans SC，网页按系统优先栈落地。生成的主文件保存在 `design-system/chux-studio/MASTER.md`、`tokens.json`、`tokens.css`。
- **Apple Design Skill / HIG**：按 `accessibility.md › Vision / Mobility`、`typography.md › Ensuring legibility`、`layout.md › Visual hierarchy / Adaptability`、`color.md › Best practices`、`materials.md › Liquid Glass`、`motion.md`、`buttons.md`、`feedback.md`、`alerts.md` 做对照审查；文字对比度全部 ≥ 4.5:1，正文可缩放，控件热区与键盘焦点可见。
- **Liquid Glass UI 文档**（`liquidglass.onemorethink.dev`，v3.4 Beta）：其组件为 React 19 + Tailwind v4 + WebGL2 的复制式组件，与本项目无构建的 Python/FastAPI + 原生 HTML/CSS/JS 技术栈不兼容，因此不引入其运行时或伪造 `GlassButton` 等组件名；只借鉴其「面板实底、玻璃用于控制面、8px 控件间距、40/48px 行高、一个主操作着色」的原则，并按 Apple 指南以 CSS `backdrop-filter` 近似 regular 玻璃。

材质边界：只给吸顶应用栏、移动端底部主导航、移动任务胶囊、对话框、媒体预览、Toast、传输面板与艺术家候选菜单使用半透明模糊；所有页面卡片、表单、日志、模型列表、图片/视频画廊均为不透明实底。顶部品牌栏与桌面主导航分离，避免固定定位被 `backdrop-filter` 包含块困住；移动端主导航固定在底部并与训练快捷栏错开。`prefers-reduced-transparency`、`prefers-contrast: more`、`prefers-reduced-motion`、`forced-colors` 与不支持 `backdrop-filter` 的浏览器均有实底/静态降级；新样式表不含 `!important`。

训练目标「二次元人物单人 / 双人 / 3人-10人 / 笔触光影画风」四张卡片的展示图位于 `webui/preset_art/`，依次为 `preset-single.jpg`、`preset-duo.jpg`、`preset-group.jpg`、`preset-style.jpg`，由服务端 `/preset-art/{name}` 只读白名单提供。它们只用于界面展示，不进入训练数据或生成提示词。

## 开发与测试

在本项目根目录用 Python 3.11 创建独立测试环境。测试依赖固定为 FastAPI 0.168.4、Starlette 1.11.2、Uvicorn 0.58.0 与 Pydantic 2.14.4，安装和更新脚本会同步同一组 Web 依赖。Next Trainer 的运行环境由其上游依赖文件管理，请勿将测试依赖安装到训练环境中。以下测试使用临时目录，无需下载模型或连接 GPU。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r tests/requirements.txt
python -m unittest discover -s tests
bash tests/test_scripts.sh
bash tests/test_update.sh
```

`install.sh` 负责安装和更新，`start.sh` 负责启动。`webui/` 包含网页、接口和 Musubi 适配代码。`scripts/` 提供网络探测与模型下载。原始镜像的历史资料见 [部署手册](Musubi_Krea2_部署手册.md)。

界面实现见 `webui/app.css`、`webui/index.html`、`webui/ui.js`；设计系统来源与取舍见 `design-system/chux-studio/REDESIGN.md`。
