# ChuX Studio · Atelier Grid 重设计记录

## 1. 参考源核验

| 来源 | 核验方式 | 状态 | 与技术栈的关系 |
| --- | --- | --- | --- |
| UI/UX Pro Max | 通过会话 skill 加载；对照上游 `nextlevelbuilder/ui-ux-pro-max-skill` main `379cf5c`；`SKILL.md` / `scripts/search.py` / `data/styles.csv` 与安装副本 SHA-256 一致；实际运行 `search.py --design-system`、`--persist --tokens css` 与 `--domain ux/style/product/typography` | 已安装、可检索、已产出 | Python 标准库脚本，离线可用 |
| Apple Design Skill | 通过会话 skill 加载；安装目录 `.git` 与上游 `dickwu/apple-design-skill` main `eb3fb3a`（1.2.3）一致；含 123 页 HIG、`web-build.md`、`tokens.md`、`contrast.mjs` | 已安装、已读取、已用脚本验收 | Markdown 规范 + Node 对比度脚本；仅作设计审查与 Web token 参考，不引入 Swift/AppKit 依赖 |
| Liquid Glass UI 文档 | 实际访问 `https://liquidglass.onemorethink.dev/docs`、`llms.txt`、`docs/installation.md`、`docs/layout.md`、`docs/ai.md` 及 `button/tabs/dialog/toast/input/select/card` 各页 Markdown | 已读取、核验为 v3.4 Beta | 组件是 **React 19 + Tailwind CSS v4 + `@/` alias + WebGL2** 的复制式源码；当前项目是 FastAPI 托管的原生 HTML/CSS/JS，无 React/Tailwind 构建链，不能直接安装或调用。仅借鉴布局/材质/动效原则，用 CSS 近似 regular glass，未伪造任何组件名、props 或包依赖。 |

### Liquid Glass 文档实际覆盖

GlassButton、GlassActionButton、GlassTabs、GlassBadge、GlassSlideToConfirm、GlassCard、RangeSlider、Switch、Checkbox、GlassSelect、GlassButtonGroup、GlassDropdownMenu、GlassPopover、GlassMenu、GlassSearch、GlassInput、GlassDialog、GlassAccordion、GlassToaster、GlassDateReel、sweepPage。例子：`GlassButton` 的 `material='clear'|'tinted'`、`size='sm'|'md'|'lg'|'xl'`；`GlassTabs` 的 `options/value/onValueChange/highlightClassName` 与 `GlassLens`；`GlassDialogContent` 的 `dim/tint/blur/optics/initialFocus/finalFocus`；`GlassCard` 的 `tint/blur/live`。文档说明引擎以 WebGL2 绘制，无 WebGL2 降级为普通磨砂面板；减少动态时仅淡入。以上为本项目未直接使用的 React API，只作为材质边界依据。

## 2. UI/UX Pro Max 输出

查询 `generative art platform creative studio professional tool`，参数 Variance 5 / Motion 3 / Density 6：

- Product category：Generative Art Platform
- 唯一主风格：**Minimalism & Swiss Style**（clean, simple, spacious, functional, white space, high contrast, geometric, sans-serif, grid-based, essential）
- Pattern：Feature-Rich Showcase；页面内部的信息架构保留真实工作流，不照搬落地页的营销 Section。
- Color notes：Neutral canvas + creative pink
- Typography：Inter / Inter；补充 `minimal modern product dashboard Chinese multilingual` 检索得到 Noto Sans SC。实际因 Apple `typography.md › Using system fonts` 不内嵌 SF，不加载外网字体，使用 `"Inter", -apple-system, "SF Pro Text", "PingFang SC", "Noto Sans SC", …` 系统优先栈。
- Key effects：subtle hover 200–250ms、清晰层级、快速加载。Motion 3/10 仅用于按钮/分段滑块/对话框反馈；未引入 GSAP/ScrollTrigger 依赖，也未做装饰性滚动揭示。
- Avoid：heavy chrome、slow loading；Pre-Delivery Checklist：SVG 图标非 emoji、可点击元素 cursor-pointer、hover 150–300ms、浅色对比 ≥4.5:1、visible focus、`prefers-reduced-motion`、375/768/1024/1440 响应式。

### 最终语义令牌

| 角色 | Light | Dark | 用途 |
| --- | --- | --- | --- |
| canvas / background | `#FAFAFA` | `#09090B` | 页面底色 |
| surface / card | `#FFFFFF` | `#141417` | 所有内容卡片、表单、列表 |
| surface-muted | `#F4F4F5` | `#1B1B20` | 输入框、次级分组、代码外辅助表面 |
| ink / foreground | `#09090B` | `#FAFAFA` | 主文字、标题 |
| ink-2 | `#3F3F46` | `#D4D4D8` | 正文、说明 |
| ink-3 | `#52525B` | `#A1A1AA` | 辅助信息、表头 |
| accent / CTA | `#EC4899` | `#F472B6` | 唯一主操作填色、选中标记、folio |
| on-accent | `#09090B` | `#240A17` | 强调色上的文字 |
| accent-strong | `#BE185D` | `#F9A8D4` | 小号强调文字/链接 |
| ok / warn / danger / info | `#15803D` / `#B45309` / `#B91C1C` / `#1D4ED8` | `#4ADE80` / `#FBBF24` / `#FCA5A5` / `#93C5FD` | 语义状态，配文字/图标，不仅靠颜色 |
| border | `#E4E4E7` | `#2A2A30` | 1px 细线 |
| focus | `#18181B` | `#F9A8D4` | 2px 可见焦点环 + 粉色 halo |

间距 4/8/12/16/20/24/32/48/64px；圆角 6/8/10/14/18/pill；主要表面不用发光描边或紫蓝霓虹渐变。

## 3. 模块映射

| 模块 | 设计令牌 | UX 准则（UI/UX Pro Max 实际检索） | Liquid Glass 参考项/边界 |
| --- | --- | --- | --- |
| 应用栏、主导航、masthead | canvas/surface/ink/accent/glass-bg；Inter 800 标题；folio 01–04 | Highlight active nav item；Update URL on state changes；visible focus；touch target | `GlassTabs` 的“travel”与单高分段只借概念，实际为 CSS `.seg-thumb` 滑块；appbar 为 regular blur 22px，非 WebGL |
| 训练工作台 / 预设 / 高级参数 / 日志 | 不透明白卡、muted 表单、粉色主 CTA、语义状态 | progressive disclosure；skeleton/spinner；form error near field；reduced motion；long text tooltip/expand | 内容层明确不用任何玻璃；`GlassCard` 不用于卡片容器 |
| 四个训练目标展示图 | `.preset-card` 白卡 + 1:1 图片框；选中 ink 边 + 粉色圆点 | one key message per card；SVG/no-emoji 以外的真实插画作为内容；alt 空因按钮已有文本标签 | 不适用，图片与卡片均为实底内容层 |
| Krea 2 图像生成 / Anima-Gem 生成 | accent 主 CTA，optimize 次操作中性按钮，artist 面板 muted | visible labels；single primary；inline status；loading/disabled；@artist overlay accessible names | `.artist-menu` 是文字密集的小浮层，采用 regular 高不透明度 fill + blur；长表单与 `GlassInput` 不采用玻璃输入 |
| MINIMAX-H3 首尾帧/分镜/预览 | surface/muted、深色媒体舞台、focus halo | visible labels；primary action；video controls native；错误就地提示 | 视频预览面板为实底深色舞台，播放按钮用粉色实底，不叠多层玻璃 |
| 文件管理 / 媒体预览 | surface/muted、danger 语义、regular dialog glass | Confirm before irreversible delete；retain values on error；空状态邀请下一步；长文件名 ellipsis+title | `GlassDialog` 的 dim + frosted pane + reduced-motion fade 概念；CSS `backdrop-filter` regular，深色媒体舞台不透明 |
| Toast / 传输 / 移动任务胶囊 | glass-bg-strong、ink、accent、ok/warn/danger | determinate progress；live feedback；brief success message；cancellable transfer | `GlassToaster` 的浮动通知概念；自定义底部位置，不自动 gather/lean 页面，避免动画干扰长任务 |
| 移动底部导航 / 训练快捷栏 | glass regular、44–50px 高度、safe-area inset | bottom navigation ≤5；no horizontal scroll；touch targets；URL deep links | 文档 `layout.md` 8px 间距与单一高度行；本项目为 4 个 tab 底部导航，在 training 时快捷栏位于其上方 20px |
| 偏好与降级 | `prefers-reduced-transparency/contrast/motion`、`prefers-color-scheme`、`@supports`、`forced-colors` | Check prefers-reduced-motion；contrast 4.5；glass readability | Apple `liquid-glass` 检查表：Reduce Transparency 用不透明实底、Increase Contrast 强边框、Reduce Motion 去位移；Chromium 上通过 CDP 模拟验证 |

## 4. Apple Design 挑刺与返工

| 发现 | 规范依据 | 处理与复测 |
| --- | --- | --- |
| UI/UX 初次生成字体 Poiret One / Didact Gothic 为 art deco，中文无字形且与专业工具气质不符 | `typography.md › Ensuring legibility / Conveying hierarchy`：字体服务层级，小字避免细字重 | 以更窄查询重生成得到 Inter，并用中文 typography 查询补 Noto Sans SC；最终系统栈，标题 800、正文 400–650，无外网字体 |
| OCR 桌面截图发现 idle 状态的 Anima-Gem 任务胶囊出现在右上 | `layout.md › Visual hierarchy`：无关内容不应抢占注意力；`accessibility.md › Cognitive` | 新增 `#gemFeedback.idle, #kreaTaskDock.idle { display:none }`，复测全部路由 `hasIdleVisible=false`、控制台零报错 |
| 移动端主导航 computed `position: fixed` 却出现在 y=-2，未固定到底部 | `layout.md › Adaptability`；`materials.md › Liquid Glass` 功能层应浮于内容之上 | 根因是 `backdrop-filter` 祖先为 fixed 后代创建包含块；将 `<nav>` 移出 `.appbar`，桌面 fixed 顶部居中、移动 fixed 底部。375px 实测 nav y=752–800、dock y=674–732，互不遮挡 |
| 901–1366px 桌面导航与右侧工具重叠最多约 39px | `layout.md › Adaptability / Guides and safe areas`；`buttons.md › Best practices` 可点区域不得被遮挡 | ≤1400px 隐藏 Next Trainer 文案只留图标，≤960px 隐藏该次要外链；901/940/980/1024/1100/1180/1220/1280/1366 全部实测 `overBrand=false overAct=false` |
| `.mode-switch { position:relative }` 后置规则覆盖导航 fixed，滚动 520px 后导航 y=-447 | `materials.md › Liquid Glass` 导航栏应保持功能层；`focus-and-selection` 持久控件不可离场 | 提高 `.studio-nav.mode-switch` 选择器优先级；滚动实测 appbar y=0、nav y=9 保持吸顶 |
| 减少动态规则只写通配 `*`，被 `.btn` 等类过渡覆盖，computed 仍 0.14s | `motion.md › Best practices`；`accessibility.md › Motion` | 使用 `#studio *`、`:root dialog *`、`#toast/#transfers` 等足够优先级；CDP reduce 模式下按钮 `transition-duration = 1e-06s`，动画迭代 1 次 |
| 减少透明度/高对比仅考虑视觉磨砂 | `liquid-glass.md` Review checklist #5；`color.md › Best practices` | `prefers-reduced-transparency` 下 appbar/dialog `backdrop-filter:none`、实底 `#FFFFFF`；`prefers-contrast: more` 加深边框/次级文字；支持检测失败时同样实底 |
| 对比度不能凭感觉 | `accessibility.md › Vision`：≤17pt 需 4.5:1；`color.md › Inclusive color` | 用 Apple `scripts/contrast.mjs` 检查 16 组浅色 + 16 组深色语义配对，全部通过；最低浅色 warn/warn-soft 4.51:1，正文 ink/surface 19.90:1，暗色正文 17.61:1 |
| 旧 CSS 25 个 `!important` 与 `.rail/.topbar` 选中器堆积 | Apple `layout.md › Visual hierarchy`；UI/UX 反模式 “heavy chrome / slow loading” | 旧 CSS 整文件移除重写为 1600 余行新设计令牌样式；新 CSS `!important` 声明数 0，旧 rail/topbar 选择器 0；隐藏语义用高优先级普通选择器实现 |

## 5. 验证范围

- 路由：`#/krea/train`、`#/krea/gen`、`#/gem`、`#/h3`、`#/files/krea`、`#/files/gem`、`#/files/h3`、`#/files/manage`
- 浏览器：Playwright Chromium；1440×900 浅/深、768×1024 浅、375×812 浅/深；另以 1440/375 视口截图与 OCR 检查文字层级、固定栏、训练首屏
- 交互：顶部四工作区切换、Krea 训练/生成、主题切换、指南 Esc 焦点回归、Krea/H3 一键优化、H3 首尾帧上传与模式互斥、图片/视频大预览播放与关闭、焦点返回、文件管理列表
- 结果：除有意省略的长文件名（CSS ellipsis + title）外，无横向溢出、无重复 ID、无控件重叠、无页面错误；`prefers-reduced-transparency/contrast/motion` 经 CDP 模拟实测
- 限制：无真实 Safari/Firefox 实机；OCR 与计算样式用于辅助视觉审查，色彩对比由数值计算而非截图估计。Apple `contrast.mjs` 的整表 `--tokens` 模式面向其自身 `apple-style.css` 命名，本项目用其 `--fg/--bg` 逐对计算全部实际语义配对。
