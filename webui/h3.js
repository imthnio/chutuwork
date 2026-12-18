(() => {
  "use strict";
  const el = key => byId("h3" + key);
  const api = "/api/h3/";
  const refs = [];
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

  async function add(files) {
    for (const file of files) {
      if (refs.length >= 3) return showToast("最多选择三张同一角色的图片");
      const url = URL.createObjectURL(file);
      try {
        const image = new Image();
        image.src = url;
        await image.decode();
        const scale = Math.min(1,1800/Math.max(image.width,image.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(image.width*scale);
        canvas.height = Math.round(image.height*scale);
        if (Math.min(canvas.width,canvas.height)<32) throw Error();
        const ctx = canvas.getContext("2d");
        ctx.fillStyle = "#fff";
        ctx.fillRect(0,0,canvas.width,canvas.height);
        ctx.drawImage(image,0,0,canvas.width,canvas.height);
        let src = canvas.toDataURL("image/jpeg",.96);
        if (src.length>3800000) src = canvas.toDataURL("image/jpeg",.85);
        if (refs.length < 3) refs.push(src);
        renderRefs();
      } catch { showToast("无法读取图片，请选择清晰的人物设定图"); }
      finally { URL.revokeObjectURL(url); }
    }
  }

  el("Drop").onclick = () => el("Input").click();
  el("Drop").ondragover = e => e.preventDefault();
  el("Drop").ondrop = e => { e.preventDefault(); add(Array.from(e.dataTransfer.files)); };
  el("Input").onchange = e => { add(Array.from(e.target.files)); e.target.value=""; };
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
          try { await add([await (await request(url)).blob()]); }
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
      : "请输入 4 到 15 秒，可输入小数。";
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

  function showVideos(names) {
    const key = JSON.stringify(names);
    if (signature === key) return;
    signature = key;
    h3FileCount = names.length;
    updateFileCount();
    el("Count").textContent = names.length+" 条";
    el("Result").hidden = !names.length;
    el("Video").pause();
    if (names.length) {
      el("Video").src = api+"video/"+names[0];
      el("Download").href = el("Video").src+"?download=true";
    } else el("Video").removeAttribute("src");
    el("History").replaceChildren();
    if (!names.length) el("History").textContent = "暂无视频";
    for (const name of names) {
      const row = document.createElement("div");
      row.className = "out-row";
      row.innerHTML = '<video controls preload="none" playsinline></video><div class="line"><small></small><a class="btn btn-sm" download>下载 MP4</a><button class="btn btn-danger btn-sm">删除</button></div>';
      const url = api+"video/"+encodeURIComponent(name);
      row.querySelector("video").src = url;
      row.querySelector("a").href = url+"?download=true";
      row.querySelector("small").textContent = name;
      row.querySelector("button").onclick = async () => {
        if (!await ask("永久删除视频 "+name+"？")) return;
        try { await request(url,{method:"DELETE"}); await poll(); }
        catch(e) { showToast(e.message); }
      };
      el("History").append(row);
    }
  }

  async function poll() {
    const current = ++version;
    try {
      const data = await get(api+"status");
      if (version !== current) return;
      showVideos(data.videos);
      if (loraKey !== JSON.stringify(data.loras)) {
        const previous = el("Lora").value;
        el("Lora").replaceChildren(new Option("不使用",""),...data.loras.map(n=>new Option(n,n)));
        if (data.loras.includes(previous)) el("Lora").value=previous;
        loraKey=JSON.stringify(data.loras);
      }
      active = ["running","stopping"].includes(data.state);
      const ready = data.engine && !data.disabled && !data.missing.length;
      el("Enable").hidden = ready || !!data.missing.length;
      el("Enable").disabled = locked || data.busy;
      el("Enable").textContent = data.engine ? "启用 MINIMAX-H3" : "安装 H3 运行环境";
      el("Start").hidden = !ready;
      el("Start").disabled = locked || data.busy;
      el("Live").hidden = !active || !data.preview;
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
      el("State").textContent = data.missing.length ? "缺少模型，请检查 H3_MODEL_DIR 或公盘。"+data.missing.join("、")
        : active || data.state==="error" ? data.message
        : data.busy ? "其他模型正在运行，请等待任务结束"
        : !ready ? "点击启用后使用本机权重。缺少内核时会安装独立 ComfyUI 环境。"
        : data.message;
      if (data.seed != null) el("State").textContent += " · 种子 "+data.seed;
      byId("tabBtnH3").title = active ? data.message : "人物参考图生成视频";
      if (!byId("paneFiles").hidden) await manager();
    } catch(e) { el("State").textContent=e.message; el("Start").disabled=true; }
  }
  window.refreshH3=poll;
  async function submit(action, payload={}) {
    if (locked) return;
    locked = true;
    el("Start").disabled = el("Enable").disabled = true;
    try { await postJSON(api+action,payload); }
    catch(e) { showToast(e.message); }
    finally { locked=false; await poll(); }
  }
  el("Form").onsubmit = e => {
    e.preventDefault();
    if (!refs.length) return showToast("请先选择人物设定图");
    const value = name=>el(name).value;
    submit("start",{images:refs.map(src=>src.split(",")[1]),prompt:value("Prompt").trim(),
      size:value("Size"),duration:Number(value("Duration")),steps:Number(value("Steps")),
      seed:value("Seed")===""?-1:Number(value("Seed")),anime:el("Anime").checked,
      audio:el("Audio").checked,lora:value("Lora"),weight:Number(value("Weight"))});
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
      showToast(d.name+" 已卸载，移除 "+d.removed+" 项");
      await poll();
      window.refreshGemFiles?.();
      window.refreshGemStatus?.();
    } catch(e) { showToast(e.message); await preview(); }
  };
  poll();
  setInterval(()=>{if (!document.hidden && (active||!byId("paneH3").hidden||!byId("paneFiles").hidden)) poll();},2500);
})();
