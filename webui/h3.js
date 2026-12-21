(() => {
  "use strict";
  const el = key => byId("h3" + key);
  const api = "/api/h3/";
  const refs = [];
  let firstFrame = "", lastFrame = "", pendingFrames = 0, trainingMode = false;
  let active = false, locked = false, version = 0, signature = "", loraKey = "";
  const get = async url => (await request(url, {cache:"no-store"})).json();

  function renderRefs() {
    el("Refs").replaceChildren(...refs.map((src,i) => {
      const button = document.createElement("button");
      button.type = "button";
      const image = new Image();
      image.src = src;
      image.alt = "设定图 " + (i+1);
      button.append(image, "图 " + (i+1) + " · 移除");
      button.onclick = () => { refs.splice(i,1); renderRefs(); };
      return button;
    }));
    el("Drop").hidden = refs.length >= 3;
    el("Library").disabled = refs.length >= 3;
  }

  async function add(files, training=false) {
    const useNames = training && el("FilenameCaption").checked;
    for (const file of files) {
      if (training && targets.length>=30) return showToast("最多 30 张目标图");
      if (!training && refs.length >= 3) return showToast("最多选择三张同一角色的图片");
      const url = URL.createObjectURL(file);
      try {
        const image = new Image();
        image.src = url;
        await image.decode();
        const scale = Math.min(1,(training?1024:1800)/Math.max(image.width,image.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(image.width*scale);
        canvas.height = Math.round(image.height*scale);
        if (Math.min(canvas.width,canvas.height)<32) throw Error();
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "#fff";
        ctx.fillRect(0,0,canvas.width,canvas.height);
        ctx.drawImage(image,0,0,canvas.width,canvas.height);
        let src = canvas.toDataURL("image/jpeg",training ? .90 : .96);
        if (src.length>3800000) src = canvas.toDataURL("image/jpeg",.85);
        if (training) { targets.push({src,caption:useNames ? filenameCaption(file) : ""}); continue; }
        if (refs.length < 3) refs.push(src);
        renderRefs();
      } catch { showToast("无法读取图片，请选择清晰的人物设定图"); }
      finally { URL.revokeObjectURL(url); }
    }
  }

  // Don't submit a text-only job while a selected reference is still loading.
  let pendingRefs = 0;
  async function addRefs(files) {
    pendingRefs++;
    try { await add(await files); }
    finally { pendingRefs--; }
  }
  async function encodeFrame(file) {
    if (!file || !/^image\/(jpeg|png|webp)$/i.test(file.type || "") && !/\.(jpe?g|png|webp)$/i.test(file.name || "")) throw Error("请选择 JPG、PNG 或 WebP 图片");
    if (file.size > 30 * 1024 * 1024) throw Error("单张图片不能超过 30 MB");
    const url = URL.createObjectURL(file);
    try {
      const image = new Image();
      image.src = url;
      await image.decode();
      if (Math.min(image.naturalWidth || image.width, image.naturalHeight || image.height) < 32) throw Error("图片尺寸过小");
      const scale = Math.min(1, 1920 / Math.max(image.naturalWidth || image.width, image.naturalHeight || image.height));
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round((image.naturalWidth || image.width) * scale));
      canvas.height = Math.max(1, Math.round((image.naturalHeight || image.height) * scale));
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      let src = canvas.toDataURL("image/jpeg", .95);
      if (src.length > 5200000) src = canvas.toDataURL("image/jpeg", .86);
      if (src.length > 7000000) throw Error("图片细节过多，请压缩后再试");
      return src;
    } finally { URL.revokeObjectURL(url); }
  }
  function syncFrameMode() {
    const keyed = !!(firstFrame || lastFrame);
    el("KeyClear").hidden = !keyed;
    el("FirstBox").hidden = !firstFrame;
    el("LastBox").hidden = !lastFrame;
    el("FirstDrop").hidden = !!firstFrame;
    el("LastDrop").hidden = !!lastFrame;
    if (firstFrame) el("FirstPreview").src = firstFrame; else el("FirstPreview").removeAttribute("src");
    if (lastFrame) el("LastPreview").src = lastFrame; else el("LastPreview").removeAttribute("src");
    el("KeyMsg").textContent = keyed
      ? "首尾帧模式已开启：" + (firstFrame && lastFrame ? "将从首帧过渡到尾帧" : firstFrame ? "仅锁定首帧，后续动作自然延展" : "仅锁定尾帧，向前自然铺垫") + "。人物设定图和参考视频已暂停使用。"
      : "";
    const showRefs = !trainingMode && !keyed;
    el("RefCard").hidden = trainingMode ? el("Task").value === "t2va" : !showRefs;
    el("RefVideoCard").hidden = trainingMode || !showRefs;
    el("ModeBadge").textContent = keyed && !trainingMode ? "首尾帧 · FL2VA · 24 fps" : "Ref2VA · 24 fps";
  }
  async function setFrame(which, file) {
    if (!file) return;
    pendingFrames++;
    el("KeyMsg").textContent = "正在读取" + (which === "first" ? "首帧" : "尾帧") + "…";
    try {
      const src = await encodeFrame(file);
      if (which === "first") firstFrame = src; else lastFrame = src;
      syncFrameMode();
    } catch (err) {
      el("KeyMsg").textContent = "无法读取图片：" + (err.message || err);
      showToast("无法读取图片，请选择 JPG、PNG 或 WebP");
    } finally { pendingFrames--; }
  }
  el("FirstInput").onchange = e => { const file = e.target.files?.[0]; e.target.value = ""; if (e.target._refreshDrop) e.target._refreshDrop(); setFrame("first", file); };
  el("LastInput").onchange = e => { const file = e.target.files?.[0]; e.target.value = ""; if (e.target._refreshDrop) e.target._refreshDrop(); setFrame("last", file); };
  el("FirstRemove").onclick = () => { firstFrame = ""; syncFrameMode(); };
  el("LastRemove").onclick = () => { lastFrame = ""; syncFrameMode(); };
  el("KeyClear").onclick = () => { firstFrame = ""; lastFrame = ""; syncFrameMode(); };
  el("Drop").onclick = () => el("Input").click();
  el("Drop").ondragover = e => e.preventDefault();
  el("Drop").ondrop = e => { e.preventDefault(); addRefs(Array.from(e.dataTransfer.files)); };
  el("Input").onchange = e => { addRefs(Array.from(e.target.files)); e.target.value=""; };
  el("Library").onclick = async () => {
    try {
      const gem = await get("/api/gem/status?all_images=true");
      const items = gem.images.map(n => ["Anima-Gem","/api/gem/image/"+encodeURIComponent(n)]);
      for (const item of lastStatusData?.gen_images || []) items.push(["Krea 2",item.url]);
      el("Picker").replaceChildren();
      if (!items.length) return showToast("还没有工作台图片，请先生成或上传人设图");
      for (const [source,url] of items) {
        const button = document.createElement("button"), image = new Image();
        image.loading = "lazy";
        image.alt = source;
        image.src = url;
        button.append(image,source);
        button.onclick = async () => {
          el("Choose").close();
          try { await addRefs(request(url).then(r=>r.blob()).then(blob=>[blob])); }
          catch(e) { showToast(e.message); }
        };
        el("Picker").append(button);
      }
      el("Choose").showModal();
    } catch(e) { showToast(e.message); }
  };
  el("Example").onclick = async () => {
    if (el("Prompt").value.trim() && !await ask("替换当前的分镜描述？",null,"替换")) return;
    el("Prompt").value = "傍晚的海边车站，夕阳从身后照亮发梢。中近景，角色听到远处列车声，转头看向镜头，眨眼后微微一笑。海风吹动发丝和衣角，镜头缓缓推进。背景是海浪声和远处的电车声，无对白，无字幕。";
  };
  function timing() {
    const seconds = el("Duration").valueAsNumber;
    const valid = el("Duration").validity.valid;
    const frames = 5+17*Math.floor((seconds*24-5)/17+.5);
    const warn = el("Size").value.includes("1344") || seconds>8;
    el("Timing").textContent = valid
      ? "按 H3 帧数规则取最近值，实际约 "+(frames/24).toFixed(2)+" 秒（"+frames+" 帧）。"+(warn?"高清或长片占用较高，建议先做短片预览。":"")
      : "请输入 5 到 15 秒，可输入小数。";
  }
  el("Duration").oninput=el("Size").onchange=timing;
  timing();
  el("Upload").onchange = async e => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    if (!/\.safetensors$/i.test(file.name) || !file.size || file.size>2*1024**3)
      return showToast("请上传不超过 2 GB 的 H3 LoRA");
    const job = new Transfer("上传 · "+file.name,file.size);
    el("Upload").disabled = true;
    try {
      const data = await transferRequest(job,{files:[file],meta:{kind:"h3_lora"}});
      job.finish("已保存 "+formatBytes(file.size));
      await poll();
      el("Lora").value = data.name;
    } catch(e) { job.finish(e.message,true); }
    finally { el("Upload").disabled = false; }
  };

  let refVideoId = "", refVideoUrl = "", uploadingRefVideo = false;
  el("RefVideoInput").onchange = async e => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    if (file.size > 80 * 1024**2) return showToast("参考视频不能超过 80 MB");
    uploadingRefVideo = true;
    el("RefVideoInput").disabled = el("RefVideoRemove").disabled = true;
    el("RefVideoMsg").textContent = `正在上传参考视频 ${file.name}…`;
    try {
      const resp = await request(`${api}upload_ref_video?filename=${encodeURIComponent(file.name)}`, {
        method: "POST",
        headers: { "Content-Type": "application/octet-stream" },
        body: file,
      });
      const data = await resp.json();
      const oldId = refVideoId;
      refVideoId = data.id;
      if (oldId) request(api+"ref_video/"+oldId,{method:"DELETE"}).catch(()=>showToast("旧参考视频将在过期后清理"));
      if (refVideoUrl) URL.revokeObjectURL(refVideoUrl);
      refVideoUrl = URL.createObjectURL(file);
      el("RefVideoPreview").src = refVideoUrl;
      el("RefVideoPreview").hidden = el("RefVideoRemove").hidden = false;
      el("RefVideoMsg").textContent = `已加载参考视频：${file.name}（建议搭配下方人物设定图或 H3 LoRA）`;
    } catch (err) {
      el("RefVideoMsg").textContent = "上传失败：" + err.message;
    } finally {
      uploadingRefVideo = false;
      el("RefVideoInput").disabled = el("RefVideoRemove").disabled = false;
    }
  };
  function clearVideo() {
    refVideoId = "";
    if (refVideoUrl) { URL.revokeObjectURL(refVideoUrl); refVideoUrl = ""; }
    el("RefVideoPreview").removeAttribute("src");
    el("RefVideoPreview").hidden = el("RefVideoRemove").hidden = true;
    el("RefVideoMsg").textContent = "";
  };
  el("RefVideoRemove").onclick = async () => {
    if (uploadingRefVideo || !refVideoId) return;
    uploadingRefVideo = true;
    el("RefVideoInput").disabled = el("RefVideoRemove").disabled = true;
    try {
      const response = await fetch(api+"ref_video/"+refVideoId,{method:"DELETE",signal:AbortSignal.timeout(15000)});
      if (!response.ok && response.status!==404) throw Error("暂时无法移除参考视频，请等任务结束后重试");
      clearVideo();
    } catch (e) { showToast(e.message); }
    finally { uploadingRefVideo = el("RefVideoInput").disabled = el("RefVideoRemove").disabled = false; }
  };
  const targets=[];
  const generationHelp = el("RefHelp").textContent;
  function mode(train) {
    trainingMode = !!train;
    el("Storyboard").hidden=el("Preview").hidden=train;
    if (train) el("Video").pause();
    el("TrainForm").hidden=el("Targets").hidden=!train;
    el("Adapter").hidden=train;
    el("KeyCard").hidden=train;
    syncFrameMode();
    el("TrainTab").setAttribute("aria-pressed",String(train));
    el("GenerateTab").setAttribute("aria-pressed",String(!train));
    el("RefRequirement").textContent=train?"必填":"选填";
    el("RefHelp").textContent=train?"训练仅用图 1 作固定参考，建议选清晰正面图。侧面、背面请放到下方训练目标图。":generationHelp;
  }
  el("Task").onchange=()=>mode(true);
  el("TrainTab").onclick=()=>mode(true);
  el("GenerateTab").onclick=()=>mode(false);
  function paintTargets() {
    el("TargetCount").textContent=targets.length+" / 30 张";
    el("TargetList").replaceChildren(...targets.map((entry,i)=>{
      const row=document.createElement("div");
      row.className="out-row";
      row.innerHTML='<img width="66" height="66" style="object-fit:contain"><input maxlength="500" placeholder="可选，描述姿势、表情和场景"><button class="btn btn-sm">移除</button>';
      row.querySelector("img").src=entry.src;
      const input=row.querySelector("input");
      input.value=entry.caption;
      input.setAttribute("aria-label","目标图 "+(i+1)+" 描述");
      input.oninput=()=>{entry.caption=input.value;};
      row.querySelector("button").onclick=()=>{targets.splice(i,1);paintTargets();};
      return row;
    }));
  }
  el("TrainInput").onchange=async e=>{
    const files=Array.from(e.target.files);
    e.target.value="";
    e.target.disabled=true;
    try { await add(files,true); }
    finally { e.target.disabled=false; paintTargets(); }
  };
  el("TrainForm").onsubmit=e=>{
    e.preventDefault();
    const targetsOnly=el("Task").value==="t2va";
    if (!targetsOnly && !refs.length) return showToast("参考图一致性模式需要一张人设图");
    if (targets.length<2) return showToast("请添加至少两张训练目标图");
    if (pendingRefs || el("TrainInput").disabled) return showToast("请等待图片读取完成");
    const images=targets.map(t=>t.src.split(",")[1]);
    if (!targetsOnly) images.unshift(refs[0].split(",")[1]);
    if (images.reduce((n,x)=>n+x.length,0)>31*1024**2) return showToast("图片总量太大，请减少目标图");
    submit("train",{images,targets_only:targetsOnly,captions:targets.map(t=>t.caption),name:el("Name").value,
      trigger:el("Trigger").value.trim(),rank:Number(el("Rank").value),resolution:Number(el("Resolution").value),
      steps:Number(el("TrainSteps").value),lr:Number(el("LR").value),task:el("Task").value});
  };
  function adapters(names) {
    el("Models").hidden=false;
    el("ModelList").replaceChildren(...names.map(name=>{
      const row=document.createElement("div");
      row.className="out-row";
      row.innerHTML='<span></span><div class="line"><button class="btn btn-soft btn-sm">用于视频</button><a class="btn btn-sm" download>下载</a><button class="btn btn-danger btn-sm">删除</button></div>';
      row.querySelector("span").textContent=name;
      const url=api+"lora/"+encodeURIComponent(name);
      row.querySelector("a").href=url;
      row.querySelector("a").download=name;
      const [use,del]=row.querySelectorAll("button");
      use.onclick=()=>{
        switchTab("h3"); mode(false); el("Adapter").querySelector("details").open=true;
        el("Lora").value=name; el("Prompt").focus();
      };
      del.onclick=async()=>{
        if (!await ask("永久删除 H3 LoRA "+name+"？")) return;
        try { await request(url,{method:"DELETE"}); await poll(); } catch(e) { showToast(e.message); }
      };
      return row;
    }));
    if (!names.length) {
      const none=document.createElement("p");
      none.className="files-empty-hint";
      none.textContent="还没有 MINIMAX-H3 LoRA，点右上角「上传 LoRA」添加。";
      el("ModelList").append(none);
    }
  }

  function cadenceLabel(name) {
    const n=name.match(/-x([234])\.mp4$/)?.[1];
    return n?"一拍"+"零一二三四"[n]+" · 每秒 "+(24/n)+" 张":"原始流畅 · 24 fps";
  }
  function showVideos(names) {
    const key = JSON.stringify(names);
    if (signature === key) return;
    signature = key;

    el("Count").textContent = names.length+" 条";
    el("Video").pause();
    if (names.length) {
      el("Current").textContent=cadenceLabel(names[0])+" · 全部视频可在文件管理中查看";
      el("Video").src = api+"video/"+names[0];
      el("Download").href = el("Video").src+"?download=true";
      el("Download").download = names[0];
    } else el("Video").removeAttribute("src");
    el("History").replaceChildren();
    if (!names.length) el("History").textContent = "暂无视频";
    for (const name of names) {
      const row = document.createElement("div");
      row.className = "out-row";
      row.dataset.video=name;
      row.innerHTML = `${pickBox("h3vid",name)}<div class="h3-video-thumb"><video muted playsinline preload="none"></video><button type="button" class="video-preview-btn" aria-label="预览视频 ${escapeHtml(name)}"><svg class="ico" aria-hidden="true"><use href="#play"/></svg></button></div><div class="line"><small></small><a class="btn btn-sm" download>下载 MP4</a><button class="btn btn-danger btn-sm">删除</button></div>`;
      const url = api+"video/"+encodeURIComponent(name);
      const thumb = row.querySelector("video");
      thumb.dataset.src = url;
      row.querySelector(".video-preview-btn").onclick = () => window.openMediaPreview?.("video", url, name, url+"?download=true");
      row.querySelector("a").href = url+"?download=true";
      row.querySelector("a").download = name;
      row.querySelector("small").textContent = cadenceLabel(name)+" · "+name.slice(3,11);
      if (!name.includes("-x")) {
        const choices=document.createElement("div");
        choices.className="line";
        for (const n of [2,3,4]) {
          const target=name.replace(".mp4","-x"+n+".mp4");
          const present=names.includes(target);
          const btn=document.createElement("button");
          btn.className="btn btn-soft btn-sm";
          btn.textContent=(present?"播放":"导出")+"一拍"+"零一二三四"[n];
          btn.onclick=async()=>{
            if (present) {
              const section=Array.from(el("History").children).find(item=>item.dataset.video===target);
              section.scrollIntoView({block:"center",behavior:"smooth"});
              el("History").querySelectorAll("video").forEach(v=>v.pause());
              section.querySelector("video").play().catch(()=>{});
            } else {
              try {
                await postJSON(api+"cadence/"+encodeURIComponent(name)+"/"+n,{});
                showToast("正在导出分拍版，完成后会出现在列表顶部");
                await poll();
              } catch(e) { showToast(e.message); }
            }
          };
          choices.append(btn);
        }
        row.append(choices);
      }
      row.querySelector(".btn-danger").onclick = async () => {
        if (!await ask("永久删除视频 "+cadenceLabel(name)+" "+name+"？")) return;
        try { await request(url,{method:"DELETE"}); await poll(); }
        catch(e) { showToast(e.message); }
      };
      el("History").append(row);
    }
    reconcile("h3vid",names.map(name=>({name})));
  }
  window.refreshH3Files=poll;

  let polling = false;
  async function poll() {
    polling = true;
    const current = ++version;
    try {
      const data = await get(api+"status");
      if (version !== current) return;
      showVideos(data.videos);
      if (!byId("paneFiles").hidden && !byId("filesH3").hidden) {
        for (const video of el("History").querySelectorAll("video:not([src])")) {
          video.preload="metadata";
          video.src=video.dataset.src+"#t=0.01";
        }
      }
      h3FileCount=data.videos.length+data.loras.length; updateFileCount();
      if (loraKey !== JSON.stringify(data.loras)) {
        const previous = el("Lora").value;
        el("Lora").replaceChildren(new Option("不使用",""),...data.loras.map(n=>new Option(n,n)));
        if (data.loras.includes(previous)) el("Lora").value=previous;
        adapters(data.loras);
        loraKey=JSON.stringify(data.loras);
      }
      active = ["running","stopping"].includes(data.state);
      const ready = data.engine && !data.disabled && !data.missing.length;
      el("Enable").hidden = ready || !!data.missing.length;
      el("Enable").disabled = locked || data.busy;
      el("Enable").textContent = data.engine ? "启用 MINIMAX-H3" : "安装 H3 运行环境";
      el("TrainStart").hidden = el("Start").hidden = !ready;
      el("TrainStart").disabled = el("Start").disabled = locked || data.busy;
      const live = active && !!data.preview;
      el("Live").hidden = !live;
      el("Empty").hidden = live || !!data.videos.length;
      el("Result").hidden = el("Download").hidden = live || !data.videos.length;
      if (live) el("Video").pause();
      if (data.preview && el("Loop").dataset.key!==data.preview) {
        el("Loop").dataset.key=data.preview;
        el("Loop").src=api+"preview/"+data.preview;
        el("Step").textContent="第 "+data.step+" 步";
      }
      if (!active) el("Loop").removeAttribute("src");
      el("Progress").hidden = !active;
      el("Progress").value = data.progress || 0;
      el("Stop").hidden = !active;
      el("Stop").disabled = data.state === "stopping";
      if (data.missing.length) {
        el("State").classList.add("has-missing");
        el("State").innerHTML = `<span>缺少 ${data.missing.length} 个模型，请检查 <code>H3_MODEL_DIR</code> 或公盘：</span><span class="missing-list">${data.missing.map(item=>`<code>${escapeHtml(item)}</code>`).join("")}</span>`;
      } else {
        el("State").classList.remove("has-missing");
        el("State").textContent = active || data.state==="error" ? data.message
          : data.busy ? "其他模型正在运行，请等待任务结束"
          : !ready ? "点击启用后使用本机权重。缺少内核时会安装独立 ComfyUI 环境。"
          : data.message;
        if (data.seed != null) el("State").textContent += " · 种子 "+data.seed;
      }
      byId("tabBtnH3").title = active ? data.message : "文字、人物参考图、参考视频或首尾帧生成视频";
      if (!byId("paneFiles").hidden && !byId("filesManage").hidden) await manager();
    } catch(e) {
      if (version === current) {
        el("State").classList.remove("has-missing");
        el("State").textContent=e.message;
        el("TrainStart").disabled=el("Start").disabled=true;
      }
    } finally { if (version === current) polling=false; }
  }
  window.refreshH3=poll;
  async function submit(action, payload={}) {
    if (locked) return;
    locked = true;
    el("TrainStart").disabled = el("Start").disabled = el("Enable").disabled = true;
    try { await postJSON(api+action,payload); }
    catch(e) { showToast(e.message); }
    finally { locked=false; await poll(); }
  }
  el("Form").onsubmit = e => {
    e.preventDefault();
    if (pendingRefs) return showToast("正在读取人物设定图，请稍候");
    if (pendingFrames) return showToast("正在读取首尾帧图片，请稍候");
    if (uploadingRefVideo) return showToast("正在上传参考视频，请稍候");
    if (!el("Prompt").value.trim()) return showToast("请先填写视频分镜");
    const value = name=>el(name).value;
    const keyed=!!(firstFrame||lastFrame);
    const frame=src=>src?src.split(",")[1]:"";
    submit("start",{images:keyed?[]:refs.map(src=>src.split(",")[1]),prompt:value("Prompt").trim(),
      first_frame:frame(firstFrame),last_frame:frame(lastFrame),
      size:value("Size"),hold:Number(value("Hold")),duration:Number(value("Duration")),steps:Number(value("Steps")),
      seed:value("Seed")===""?-1:Number(value("Seed")),anime:el("Anime").checked,
      audio:el("Audio").checked,lora:value("Lora"),weight:Number(value("Weight")),ref_video:keyed?"":refVideoId});
  };
  el("Stop").onclick=()=>submit("stop");
  el("Enable").onclick=()=>submit("enable");

  const dialog = byId("removeModel");
  let model, token, confirm, previewVersion=0, managerKey="";
  async function manager() {
    const rows = await get("/api/uninstall/models");
    if (JSON.stringify(rows)===managerKey) return;
    managerKey=JSON.stringify(rows);
    byId("modelCards").replaceChildren(...rows.map(item=>{
      const row=document.createElement("div");
      row.className="out-row";
      row.innerHTML='<div><b></b><small></small></div><button class="btn btn-sm"></button>';
      row.querySelector("b").textContent=item.name;
      row.querySelector("small").textContent=item.error || (item.status+" · 本地 "+formatBytes(item.bytes));
      const button=row.querySelector("button");
      button.textContent=item.present?"卸载模型":"前往安装";
      button.classList.add(item.present?"btn-danger":"btn-soft");
      button.disabled=!!item.error;
      button.setAttribute("aria-label",button.textContent+" "+item.name);
      button.onclick=()=>{
        if (item.present) return openRemove(item.model);
        switchTab(item.model);
        if (item.model==="krea") { openEnvironment(); focusModels(); }
      };
      return row;
    }));
  }
  const options = () => ({model, personal:byId("removePersonal").checked,runtime:byId("removeRuntime").checked});
  const answer = byId("removeAnswer"), go = byId("removeGo");
  answer.oninput=()=>{go.disabled=!token || answer.value!==confirm;};
  async function preview() {
    const current=++previewVersion;
    token=null;
    answer.value="";
    go.disabled=true;
    byId("removeList").textContent="正在核对本地文件…";
    byId("removeNotes").textContent="";
    try {
      const d=await postJSON("/api/uninstall/preview",options());
      if (current!==previewVersion) return;
      token=d.token;
      confirm="卸载"+d.name;
      byId("runtimeChoice").hidden=!d.runtime;
      byId("removeTitle").textContent="卸载 "+d.name;
      byId("removeLabel").textContent="请输入「"+confirm+"」确认";
      const groups=Object.entries(d.groups);
      const total=groups.reduce((n,[,g])=>n+g.bytes,0);
      byId("removeList").innerHTML=groups.map(([label,g])=>
        '<div class="out-row"><span>'+escapeHtml(label)+'</span><b>'+g.count+' 项 · '+formatBytes(g.bytes)+'</b></div>').join("")+
        '<p><b>预计释放 '+formatBytes(total)+'</b> · 不计公盘链接和共享硬链接</p>';
      byId("removeNotes").textContent=d.notes.join(" ");
      answer.oninput();
    } catch(e) { if (current===previewVersion) byId("removeList").textContent=e.message; }
  }
  function openRemove(kind){
    model=kind;
    byId("removePersonal").checked=byId("removeRuntime").checked=false;
    byId("runtimeChoice").hidden=true;
    byId("removeTitle").textContent="卸载模型";
    byId("removeLabel").textContent="";
    dialog.showModal();
    preview();
  }
  byId("removePersonal").onchange=byId("removeRuntime").onchange=preview;
  go.onclick=async()=>{
    go.disabled=true;
    try {
      const d=await postJSON("/api/uninstall/confirm",{...options(),token,confirm:answer.value});
      dialog.close();
      if (model==="h3") clearVideo();
      showToast(d.name+" 已卸载，移除 "+d.removed+" 项");
      await poll();
      window.refreshGemFiles?.();
      window.refreshGemStatus?.();
    } catch(e) { showToast(e.message); await preview(); }
  };
  syncFrameMode();
  poll();
  setInterval(()=>{if (!polling && !document.hidden && (active||!byId("paneH3").hidden||!byId("paneFiles").hidden)) poll();},2500);
})();
