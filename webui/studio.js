"use strict";

const DEFAULT_STYLE_ANCHOR_PROMPT = "Modern Japanese anime illustration style, delicate and ethereal aesthetic. Ultra-fine colored lineart with subtle warm reddish-brown outlines instead of harsh black lines. Hybrid cel-shading and soft painterly rendering, combining crisp shadow edges with smooth airbrush gradients and translucent light layers. Feather-light, wispy brushwork with a slightly hazy, soft-focus finish. Dramatic backlighting and luminous glowing rim light, featuring prominent bloom, halation, and radiant highlight bleed. Subtle subsurface scattering with warm pinkish saturation along the shadow boundaries. Low-saturation, muted pastel palette with refined cool-and-warm color contrast: cool desaturated lavender-gray shadows balanced against warm creamy-gold highlights. Cinematic shallow depth of field, heavily blurred atmospheric background filled with soft circular bokeh and floating light particles, creating a dreamy, airy, and luminous mood.";

const characterKeys = ["gender","age","character_type","face","mood","features",
  "custom_prompt","fixed_traits","variable_traits","manual_prompt"];
let previewTimer, previewVersion = 0, sampleSignature = "";
let referenceImage = "", readingReference = false;

function activePresetKey() {
  return typeof currentPreset === "string" ? currentPreset : "anime";
}

function isStyleMode() {
  return activePresetKey() === "style";
}

function promptFields() {
  const values = {};
  if (isStyleMode()) {
    // 画风模式复用后端的三项训练描述能力，但不读取隐藏的人物特征：
    // character_enabled = 统一绑定触发词；manual_prompt = 补充画风锚点；
    // fixed_traits = 从每张描述中略去的画风词。
    for (const id of characterKeys) values[id] = "";
    values.character_enabled = byId("style_bind_enabled").checked;
    values.manual_prompt = byId("style_anchor_prompt").value.trim();
    values.fixed_traits = byId("style_exclude").value.trim();
  } else {
    for (const id of characterKeys) values[id] = byId(id).value.trim();
    values.character_enabled = byId("character_enabled").checked;
  }
  values.sample_scenes = byId("sample_scenes").value.trim();
  values.sample_enabled = byId("sample_enabled").checked;
  values.sample_seed = byId("sample_seed").value === "" ? null : Number(byId("sample_seed").value);
  values.sample_interval = Number(byId("sample_interval").value);
  return values;
}

function restorePrompts(cfg, preset = null) {
  const style = (preset || cfg.preset || activePresetKey()) === "style";
  if (style) {
    for (const id of ["gender","age","character_type","face","mood","features","custom_prompt","variable_traits"]) byId(id).value = cfg[id] ?? "";
    byId("character_enabled").checked = false;
    byId("manual_prompt").value = "";
    byId("style_bind_enabled").checked = cfg.character_enabled !== undefined ? !!cfg.character_enabled : true;
    byId("style_anchor_prompt").value = cfg.manual_prompt ?? DEFAULT_STYLE_ANCHOR_PROMPT;
    byId("style_exclude").value = cfg.fixed_traits ?? "";
  } else {
    for (const id of characterKeys) byId(id).value = cfg[id] ?? "";
    byId("character_enabled").checked = !!cfg.character_enabled;
    byId("style_bind_enabled").checked = true;
    byId("style_anchor_prompt").value = DEFAULT_STYLE_ANCHOR_PROMPT;
    byId("style_exclude").value = "";
  }
  for (const id of ["sample_scenes","sample_interval","sample_seed"]) byId(id).value = cfg[id] ?? "";
  byId("sample_enabled").checked = !!cfg.sample_enabled;
  byId("profile").open = !!(cfg.character_enabled || cfg.sample_enabled || cfg.use_turbo_dit);
  byId("manual_prompt").hidden = !cfg.manual_prompt;
  previewPrompts();
}

function applyPresetMode(key = activePresetKey()) {
  const style = key === "style";
  byId("characterProfile").hidden = style;
  byId("styleProfile").hidden = !style;
  setText("profileTitle", style ? "画风绑定与训练提示词" : "人物特征与训练提示词");
  if (style) {
    byId("triggerWord").placeholder = "例如 my_artist_style";
    setText("triggerHelp", "建议填写专属画风触发词。每张训练图都会绑定它，出图时带上同一触发词并加载该 LoRA。");
    setText("commonCaptionTitle", "画风绑定预览");
    setText("sampleScenesLabel", "测试提示词 · 每行一个场景，最多 6 个（自动带上画风触发词）");
    byId("sample_scenes").placeholder = "银发少女在雪地里回头微笑\n黑发少年坐在窗边看书";
  } else {
    byId("triggerWord").placeholder = "例如 sora_k2";
    setText("triggerHelp", "上传时自动写入描述，出图时用它唤起特征。");
    setText("commonCaptionTitle", "全局训练描述");
    setText("sampleScenesLabel", "测试提示词 · 每行一个场景，最多 6 个");
    byId("sample_scenes").placeholder = "正面特写，温柔微笑\n侧面全身，站在窗边";
  }
  updatePromptPanel();
  previewPrompts();
}

function updatePromptPanel() {
  const turbo = byId("useTurboDit").checked;
  const testing = turbo || byId("sample_enabled").checked;
  const style = isStyleMode();
  const enabled = style ? byId("style_bind_enabled").checked : byId("character_enabled").checked;
  byId("sceneSettings").hidden = !testing;
  byId("sample_enabled").disabled = turbo;
  byId("sample_enabled").indeterminate = turbo && !byId("sample_enabled").checked;
  for (const id of ["sample_seed","sample_interval"]) byId(id).disabled = !testing;
  if (style) {
    byId("editCommon").hidden = true;
    byId("manual_prompt").hidden = true;
    byId("manualHelp").hidden = true;
    setText("sampleHelp", "测试时自动带上画风触发词；场景写清新角色、动作和地点，不要重复写画风词。留空使用触发词或首图描述。当前使用 " +
      (turbo ? "Turbo，显存块交换须为 0。" : "Raw，允许显存块交换。") + "测试会增加训练用时。");
    const binding = enabled ? (byId("triggerWord").value.trim() ? "画风绑定" : "画风绑定 · 待填触发词") : "";
    setText("profileMode", [binding, testing && "定期测试"].filter(Boolean).join(" · ") || "只使用触发词");
  } else {
    byId("editCommon").hidden = false;
    byId("manualHelp").hidden = byId("manual_prompt").hidden;
    setText("sampleHelp", "自动带上触发词，留空使用触发词或首图描述。当前使用 " +
      (turbo ? "Turbo，显存块交换须为 0。" : "Raw，允许显存块交换。") + "测试会增加训练用时。");
    setText("profileMode", [enabled && "全局描述",testing && "定期测试"].filter(Boolean).join(" · ") || "可选");
    setText("editCommon",byId("manual_prompt").hidden ? "手动修改" : "恢复自动合成");
    byId("editCommon").disabled = enabled && byId("manual_prompt").hidden;
  }
}

function previewPrompts() {
  clearTimeout(previewTimer);
  const version = ++previewVersion;
  const style = isStyleMode();
  const enabled = style ? byId("style_bind_enabled").checked : byId("character_enabled").checked;
  const common = byId("commonCaption");
  const cards = document.querySelectorAll("#thumbGrid [data-filename]");
  if (!enabled) {
    common.textContent = style
      ? "勾选「统一把画风触发词绑定到每张训练图的描述」后，在这里预览每张图的最终描述。"
      : "启用后在这里预览，实际训练描述显示在每张图下方。";
    cards.forEach(el=>el.textContent="");
    return;
  }
  previewTimer = setTimeout(async()=>{
    try {
      const body = {...promptFields(), preset:activePresetKey(), project:byId("projectName").value.trim(), trigger_word:byId("triggerWord").value.trim()};
      const res = await request("/api/prompts/preview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
      const data = await res.json();
      if (version !== previewVersion) return;
      if (!style) byId("editCommon").disabled = false;
      common.dataset.draft = data.draft;
      common.textContent = data.common || (style ? "请在上方填写画风触发词，例如 my_artist_style" : "请填写触发词或人物特征");
      cards.forEach(el=>el.textContent=data.captions[el.dataset.filename] || "");
    } catch (error) {
      if (version !== previewVersion) return;
      common.textContent = error.message;
      cards.forEach(el=>el.textContent="");
    }
  },200);
}

function renderStudioResults(data) {
  const samples = data.samples || [];
  const sig = JSON.stringify(samples);
  if (sig !== sampleSignature) {
    sampleSignature = sig;
    byId("samples").hidden = !samples.length;
    byId("sampleGrid").replaceChildren(...samples.map(item=>{
      const a = document.createElement("a"), img = new Image();
      a.href = img.src = item.url;
      a.target = "_blank";
      a.rel = "noopener";
      img.loading = "lazy";
      img.alt = "第 " + item.epoch + " 轮 · 场景 " + item.scene;
      a.append(img,img.alt,document.createElement("br"),"种子 " + item.seed);
      return a;
    }));
  }
  const gen = data.generate || {};
  setText("lastRef",gen.reference_caption ? "本次采用的参考描述 · " + gen.reference_caption : "");
  byId("promptDetails").hidden = !gen.effective_prompt;
  setText("effectivePrompt",gen.effective_prompt || "");
  const sizeLabel = gen.base_size
    ? (gen.hires_enabled && gen.final_size ? `${gen.base_size} → ${gen.final_size}` : gen.base_size)
    : "";
  const settings = [
    gen.sampler,
    sizeLabel,
    gen.steps && `${gen.steps} 步`,
    gen.guidance_scale != null && `CFG ${gen.guidance_scale}`,
    gen.hires_enabled && `Lanczos ${gen.hires_scale}× · 二次采样 ${gen.hires_steps} 步（从第 ${gen.hires_start_step} 步开始）`,
  ];
  if (gen.reference_mode) {
    settings.push((gen.reference_mode==="deep" ? "深度参考 " : "普通参考 ")+gen.reference_strength+"%");
    if (gen.subject_priority) settings.push("人物与提示词优先");
    const keys = gen.reference_aspects || [];
    const labels = Array.from(byId("refAspects").querySelectorAll("input")).filter(el=>keys.includes(el.value));
    settings.push(labels.length ? "提取"+labels.map(el=>el.parentElement.textContent.trim()).join("、") : "沿用已填写的描述");
  }
  setText("actualSettings",settings.filter(Boolean).join(" · "));
}

function referencePayload() {
  if (!referenceImage) return null;
  return {image:referenceImage, subject_priority:byId("subjectPriority").checked, mode:byId("refMode").value, strength:Number(byId("refStrength").value),
    aspects:Array.from(document.querySelectorAll("#refAspects input:checked"),el=>el.value)};
}

function updateReference() {
  const deep = byId("refMode").value === "deep";
  const loaded = !!referenceImage;
  byId("refPreview").hidden = byId("refSettings").hidden = byId("clearRef").hidden = !loaded;
  setText("refLabel",loaded ? "点击更换参考图" : "点击上传、拖放或粘贴参考图");
  byId("refPercent").value = byId("refStrength").value + "%";
  const priority = byId("subjectPriority").checked;
  const strong = Number(byId("refStrength").value)>=70;
  const hint = priority ?
    "填写目标描述或选择 LoRA 后，参考图只提供粗略明暗和布局。建议从 50% 开始，越高越贴近构图。姿势和人物可能有偏差。" :
    "整张彩图会居中裁切并参与采样，包括脸、发色和衣着。" + (strong ? "当前强度较高，容易复现原图，想换人物请开启优先模式。" : "越高越保留原图。");
  setText("refHint",deep ? hint : "仅从参考图提取文字，强度越高，要求提取的细节越多。");
}

async function loadReference(file) {
  if (!file || readingReference) return;
  if (!/^image\/(png|jpeg|webp|bmp)$/i.test(file.type) || file.size > 30*1024**2)
    return showToast("请选择不超过 30 MB 的 JPG、PNG、WebP 或 BMP");
  readingReference = true;
  let bitmap;
  try {
    bitmap = await createImageBitmap(file);
    if (Math.min(bitmap.width,bitmap.height)<16 || bitmap.width*bitmap.height>40000000)
      throw new Error("参考图短边至少 16 像素，最多 4000 万像素");
    const scale = Math.min(1,2048/Math.max(bitmap.width,bitmap.height));
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(bitmap.width*scale);
    canvas.height = Math.round(bitmap.height*scale);
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(bitmap,0,0,canvas.width,canvas.height);
    const url = canvas.toDataURL("image/jpeg",.94);
    referenceImage = url.split(",")[1];
    byId("refPreview").src = url;
    updateReference();
  } catch (e) { showToast(e.message || "无法读取参考图"); }
  finally { bitmap?.close(); readingReference = false; }
}

function bindImagePrompts() {
  const dialog = byId("imagePromptDialog");
  const field = byId("savedPrompt");
  let version = 0;
  dialog.onclose = ()=>{
    version++;
    field.value = "";
    byId("promptThumbnail").removeAttribute("src");
    setText("savedCaption","");
    setText("savedNegative","");
  };
  async function view(event) {
    const button = event.target.closest("[data-image-prompt]");
    if (!button) return;
    const id = ++version;
    const filename = button.dataset.imagePrompt;
    const url = "/api/gen_images/" + encodeURIComponent(filename);
    byId("promptThumbnail").src = url;
    setText("promptFilename",filename);
    setText("promptCopyState","");
    setText("promptState","正在读取提示词…");
    byId("promptSeed").hidden = byId("promptContent").hidden = true;
    dialog.showModal();
    try {
      const row = await (await request(url+"/prompt")).json();
      if (id !== version || !dialog.open) return;
      if (!row) {
        setText("promptState","这张图片没有可用的提示词记录。旧版生成的图片可能未保存提示词。");
        return;
      }
      field.value = row.prompt;
      field.scrollTop = 0;
      byId("promptSeed").hidden = row.seed == null;
      setText("promptSeed","种子 "+row.seed);
      for (const [key,text] of [["savedCaption",row.reference_caption],["savedNegative",row.negative_prompt]]) {
        const box = byId(key+"Box");
        box.open = false;
        box.hidden = !text;
        setText(key,text || "");
      }
      setText("promptState","");
      byId("promptContent").hidden = false;
    } catch (error) {
      if (id === version) setText("promptState","无法读取提示词，"+error.message);
    }
  }
  byId("mgrImgGallery").addEventListener("click",view);
  byId("copyImagePrompt").onclick = async()=>{
    const id = version;
    let copied = false;
    try {
      await navigator.clipboard.writeText(field.value);
      copied = true;
    } catch {
      if (id !== version) return;
      field.focus();
      field.select();
      try { copied = document.execCommand("copy"); } catch {}
    }
    if (id === version) setText("promptCopyState",copied ? "已复制提示词" : "已选中全文，请手动复制");
  };
}

function bindStudio() {
  bindImagePrompts();
  byId("profile").addEventListener("input",e=>{
    if (isStyleMode()) {
      if (["style_anchor_prompt","style_exclude"].includes(e.target.id)) byId("style_bind_enabled").checked = true;
    } else if (characterKeys.includes(e.target.id)) byId("character_enabled").checked = true;
    previewPrompts();
  });
  for (const id of ["triggerWord","projectName"]) byId(id).addEventListener("input",previewPrompts);
  byId("editCommon").onclick = ()=>{
    if (isStyleMode()) return;
    const field = byId("manual_prompt");
    if (field.hidden) {
      field.value = byId("character_enabled").checked ? byId("commonCaption").dataset.draft || "" : "";
      field.hidden = false;
      field.focus();
      byId("character_enabled").checked = true;
    } else {
      field.hidden = true;
      field.value = "";
    }
    previewPrompts();
    renderTomlPreview();
  };
  const zone = byId("refDrop"), file = byId("refFile");
  zone.onclick = ()=>file.click();
  file.onchange = ()=>{loadReference(file.files[0]); file.value="";};
  zone.ondragover = e=>{e.preventDefault(); zone.classList.add("drag");};
  zone.ondragleave = ()=>zone.classList.remove("drag");
  zone.ondrop = e=>{e.preventDefault(); zone.classList.remove("drag"); loadReference(e.dataTransfer.files[0]);};
  document.addEventListener("paste",e=>{
    if (byId("paneGen").hidden || document.querySelector("dialog[open]")) return;
    const image = Array.from(e.clipboardData?.files || []).find(f=>f.type.startsWith("image/"));
    if (image) { e.preventDefault(); loadReference(image); }
  });
  byId("clearRef").onclick = ()=>{
    referenceImage = "";
    byId("refPreview").removeAttribute("src");
    updateReference();
  };
  byId("subjectPriority").onchange = byId("refMode").onchange = byId("refStrength").oninput = updateReference;
  byId("refStops").onclick = e=>{
    if (e.target.tagName === "BUTTON") { byId("refStrength").value = e.target.value; updateReference(); }
  };
  applyPresetMode(activePresetKey());
  updateReference();
}
