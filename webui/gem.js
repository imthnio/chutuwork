(() => {
  const el=id=>document.getElementById("gem"+id);
  el("Neg").value="worst quality, low quality, blurry, jpeg artifacts, watermark, signature, text, sketch, lineart, monochrome, greyscale, unfinished, draft, flat white background, thick outlines, heavy lineart, bold lines, dark outlines, comic outlines, 3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, bad hands, extra fingers, fused fingers, missing fingers, mutated hands, deformed eyes";
  const imageURL=name=>"/api/gem/image/"+encodeURIComponent(name);
  let sig="",timer,version=0,gemActive=false;
  const STEP_STORE="gem_step_track_v1";
  let stepTrack={total:0,samples:[]};
  try {
    const saved=JSON.parse(sessionStorage.getItem(STEP_STORE)||"null");
    if(saved&&saved.total&&Array.isArray(saved.samples)) stepTrack=saved;
  } catch {}
  function saveStepTrack(){
    try { sessionStorage.setItem(STEP_STORE,JSON.stringify(stepTrack)); } catch {}
  }
  function formatStepEta(sec){
    sec=Math.max(0,Math.round(sec));
    const h=Math.floor(sec/3600),m=Math.floor((sec%3600)/60),s=sec%60;
    if(h) return `${h} 小时 ${m} 分`;
    if(m) return `${m} 分 ${s} 秒`;
    return `${s} 秒`;
  }
  function stepMetrics(active,msg){
    if(!active){
      if(stepTrack.total){stepTrack={total:0,samples:[]};saveStepTrack();}
      return "";
    }
    const match=String(msg||"").match(/(\d+)\s*\/\s*(\d+)\s*步/);
    if(!match) return "";
    const cur=Number(match[1]),total=Number(match[2]),now=Date.now();
    if(!total) return "";
    if(stepTrack.total!==total||(stepTrack.samples.length&&cur<stepTrack.samples[stepTrack.samples.length-1].cur)){
      stepTrack={total,samples:[]};
    }
    const last=stepTrack.samples[stepTrack.samples.length-1];
    if(!last||cur>last.cur){
      stepTrack.samples.push({cur,t:now});
      if(stepTrack.samples.length>10) stepTrack.samples.shift();
      saveStepTrack();
    }
    if(stepTrack.samples.length<2) return " · 计算速度中…";
    const first=stepTrack.samples[0],end=stepTrack.samples[stepTrack.samples.length-1];
    const dt=(end.t-first.t)/1000,ds=end.cur-first.cur;
    if(dt<=0||ds<=0) return "";
    const rate=ds/dt;
    const speed=rate>=1?`${rate.toFixed(2)} 步/秒`:`${(1/rate).toFixed(2)} 秒/步`;
    const remSec=(total-cur)/rate;
    let eta="即将完成";
    if(cur<total){
      const endDate=new Date(Date.now()+1000*remSec);
      const clock=endDate.toLocaleTimeString("zh-CN",{hour:"2-digit",minute:"2-digit",hour12:false});
      const dayPrefix=endDate.getDate()!==new Date().getDate()?"明天 ":"";
      eta=`预计还需 ${formatStepEta(remSec)}（约 ${dayPrefix}${clock} 完成）`;
    }
    return ` · 速度 ${speed} · ${eta}`;
  }
  async function reuseSettings(name) {
    try {
      const row=await (await request("/api/gem/settings/"+encodeURIComponent(name))).json();
      for(const field of ["Prompt","Neg","Size","Steps","Cfg","Seed","Weight","Lora","Denoise"]) el(field).value=row[field];
      if(row.Upscale) el("Upscale").value=String(row.Upscale);
      el("Denoise").oninput();el("Remove").click();
      el("Msg").textContent=row.hadReference?"已复用参数，请重新上传原参考图。":"已填入这张图的参数。清空种子即可随机生成。";
      el("Prompt").focus();
    } catch(e) {el("Msg").textContent=e.message}
  }
  async function poll(force=false) {
    clearTimeout(timer);
    const v=++version;
    if(uploading||(!force&&byId("paneGem").hidden&&byId("installBanner").hidden&&!gemActive)) return;
    let wait=7000;
    try {
      const data=await (await request("/api/gem/status",{cache:"no-store"})).json();
      if(v!==version) return;
      gemFileCount=(data.count||0)+(data.loras||[]).length;updateFileCount();
      ready=data.ready;display();listModels(data.loras);disable(data.busy);
      const active=["running","stopping"].includes(data.state);
      const installing=active&&data.mode==="install";
      byId("installBanner").hidden=!installing;
      if(installing){
        byId("installDetail").textContent=data.message;
        if(data.progress) byId("installPercent").value=data.progress;
        else byId("installPercent").removeAttribute("value");
      }
      el("Start").hidden=active; el("Start").disabled=data.busy;
      el("Stop").hidden=!active; el("Stop").disabled=data.state==="stopping";
      gemActive=active&&!installing;
      const pct=Number(data.progress)||0;
      el("Meter").hidden=!gemActive;
      el("Pct").hidden=!gemActive||!pct;
      if(pct){setProgress(el("Progress"),pct);el("Pct").textContent=pct+"%"}
      else setProgress(el("Progress"),null);
      const metrics=stepMetrics(active,data.message);
      const statusLine=data.busy&&!active?"请等待工作台中的其他任务结束":data.message+metrics+(data.seed!=null?" · 种子 "+data.seed:"");
      el("Msg").textContent=statusLine;
      el("Msg").title=statusLine;
      el("Msg").style.color=data.state==="error"?"var(--danger)":"";
      el("Feedback").dataset.state=data.state||"idle";
      const showDock=gemActive||(!byId("paneGem").hidden&&(data.state==="error"||data.state==="done"||data.busy||!data.ready));
      el("Feedback").classList.toggle("idle",!showDock);
      if(el("TrainStatus")){
        const trActive=active&&data.mode==="train";
        el("TrainStatus").textContent=trActive?statusLine:(data.state==="done"&&data.mode==="train"?"训练完成":"等待开始训练");
        el("TrainPct").textContent=trActive?(pct+"%"):(data.state==="done"&&data.mode==="train"?"100%":"0%");
        setProgress(el("TrainProgress"),trActive?(pct||null):(data.state==="done"&&data.mode==="train"?100:0));
      }
      if(active) wait=1200;
      const key=data.images.join(",");
      if(key!==sig&&!active) {
        sig=key;
        window.refreshGemFiles();
      }
    } catch(e){el("Msg").textContent=e.message}
    finally{if(v===version) timer=setTimeout(poll,wait)}
  }
  window.refreshGemStatus=()=>poll(true);
  let ready=false,training=false,uploading=false,modelsSig="",reference=null,crop=null,origin=null;
  try { training=sessionStorage.getItem("gem_mode")==="train"; } catch {}
  function display() {
    window.gemReady=ready;
    window.gemTrainingMode=training;
    el("Install").hidden=ready;
    el("Bar").hidden=!ready||byId("paneGem").hidden;
    el("Training").hidden=!ready||!training;
    el("Drawing").hidden=!ready||training;
    if(!byId("paneGem").hidden) byId("envBtn").hidden=training;
    for(const [name,on] of [["TrainTab",training],["DrawTab",!training]]) {
      el(name).setAttribute("aria-pressed",on);
    }
  }
  el("TrainTab").onclick=()=>{training=true;try{sessionStorage.setItem("gem_mode","train")}catch{}display()};
  el("DrawTab").onclick=()=>{training=false;try{sessionStorage.setItem("gem_mode","draw")}catch{}display()};
  el("Skip").onclick=()=>switchTab("train");
  function listModels(names){
    const sig=JSON.stringify(names);
    if(sig===modelsSig)return;
    modelsSig=sig;
    const prev=el("Lora").value;
    el("Lora").replaceChildren(new Option("不使用",""));
    el("Models").replaceChildren();
    if(!names.length)el("Models").textContent="还没有训练成品";
    for(const name of names){
      const label=name.replace(/\.safetensors$/,"");
      el("Lora").add(new Option(label,name));
      const row=document.createElement("div"),title=document.createElement("span");
      row.className="line";title.textContent=label;
      const use=document.createElement("button"),save=document.createElement("a");
      use.className="btn btn-soft btn-sm";use.textContent="用于出图";
      use.onclick=()=>{
        el("Lora").value=name;
        const trigger=el("Trigger").value.trim();
        if(trigger&&name.startsWith(el("Name").value+"-")&&!el("Prompt").value.includes(trigger))
          el("Prompt").value=trigger+", "+el("Prompt").value;
        el("DrawTab").click();el("Prompt").focus();
      };
      save.className="btn btn-sm";save.download=name;save.textContent="下载";
      save.href="/api/gem/lora/"+encodeURIComponent(name);
      row.append(title,use,save);el("Models").append(row);
    }
    if(names.includes(prev))el("Lora").value=prev;
  }
  el("UploadLora").onclick=()=>el("LoraFile").click();
  el("LoraFile").onchange=async()=>{
    const files=Array.from(el("LoraFile").files||[]);
    el("LoraFile").value="";
    if(!files.length) return;
    const hint=el("LoraMsg");
    const valid=[];
    let skipped=0;
    for(const file of files){
      if(!file.name.toLowerCase().endsWith(".safetensors")||!file.size||file.size>2*1024**3){skipped++;continue}
      const job=new Transfer("上传 · "+file.name,file.size);
      job.phase="排队等待上传…";
      job.paint();
      valid.push({file,job});
    }
    if(!valid.length){hint.textContent="请选择不超过 2 GB 的 .safetensors 格式 Anima LoRA 文件。";return}
    el("UploadLora").disabled=true;
    hint.textContent=`正在并发上传 ${valid.length} 个 Anima LoRA…`;
    let lastUploaded="",ok=0,failed=0,cursor=0;
    const run=async()=>{
      while(cursor<valid.length){
        const {file,job}=valid[cursor++];
        job.phase="";
        job.paint();
        try {
          const data=await transferRequest(job,{files:[file],meta:{kind:"gem_lora"}});
          lastUploaded=data.name||file.name;
          ok++;
          job.finish("已保存 "+formatBytes(file.size));
        } catch(e){
          failed++;
          job.finish(e.message,true);
        }
      }
    };
    try {
      await Promise.all(Array.from({length:Math.min(3,valid.length)},run));
      if(ok){
        modelsSig="";
        await poll();
        if(lastUploaded) el("Lora").value=lastUploaded;
      }
      const parts=[`已上传 ${ok} 个 Anima LoRA`];
      if(failed) parts.push(`${failed} 个失败`);
      if(skipped) parts.push(`${skipped} 个格式/大小不符已跳过`);
      hint.textContent=parts.join("，");
    } finally {
      el("UploadLora").disabled=false;
    }
  };
  el("Prompt").addEventListener("keydown",e=>{
    if((e.metaKey||e.ctrlKey)&&e.key==="Enter"&&!el("Start").disabled&&!el("Start").hidden){
      e.preventDefault();
      el("Form").requestSubmit();
    }
  });
  const canvas=el("Canvas"),ctx=canvas.getContext("2d");
  function paint(){
    if(!reference)return;
    canvas.width=reference.width;canvas.height=reference.height;
    ctx.drawImage(reference,0,0);
    if(crop){
      ctx.fillStyle="#10122688";ctx.fillRect(0,0,canvas.width,canvas.height);
      ctx.drawImage(reference,...crop,...crop);
      ctx.strokeStyle="#fff";ctx.lineWidth=Math.max(2,canvas.width/200);ctx.strokeRect(...crop);
    }
  }
  function point(e){
    const r=canvas.getBoundingClientRect();
    const clamp=n=>Math.min(1,Math.max(0,n));
    return [clamp((e.clientX-r.left)/r.width)*canvas.width,clamp((e.clientY-r.top)/r.height)*canvas.height];
  }
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);origin=point(e)};
  canvas.onpointermove=e=>{
    if(!origin)return;
    const [x,y]=point(e),[a,b]=origin;
    crop=[Math.min(x,a),Math.min(y,b),Math.abs(x-a),Math.abs(y-b)];paint();
  };
  canvas.onpointerup=canvas.onpointercancel=()=>{origin=null;if(crop&&Math.min(...crop.slice(2))<32)crop=null;paint()};
  el("Reset").onclick=()=>{crop=null;paint()};
  el("Denoise").oninput=()=>el("Amount").textContent=Math.round(el("Denoise").value*100)+"%";
  el("Remove").onclick=()=>{reference=null;crop=null;el("File").value="";el("RefPanel").hidden=el("Remove").hidden=true};
  async function scaled(file){
    if(!file||file.size>30*1024**2)throw Error("请选择 30 MB 以内的图片");
    const img=new Image(),url=URL.createObjectURL(file);
    try {
      img.src=url;await img.decode();
      const f=Math.min(1,1600/Math.max(img.naturalWidth,img.naturalHeight));
      const c=document.createElement("canvas");
      c.width=Math.round(img.naturalWidth*f);c.height=Math.round(img.naturalHeight*f);
      const g=c.getContext("2d");g.fillStyle="white";g.fillRect(0,0,c.width,c.height);
      g.drawImage(img,0,0,c.width,c.height);return c;
    }finally{URL.revokeObjectURL(url)}
  }
  el("File").onchange=async()=>{
    try {
      reference=await scaled(el("File").files[0]);crop=null;paint();
      el("RefPanel").hidden=el("Remove").hidden=false;
    }catch(e){el("Remove").click();el("Msg").textContent=e.message}
  };
  let datasetFiles=[];
  function renderDataset(){
    const nodes=[];
    for(const item of datasetFiles){
      const wrap=document.createElement("span");
      wrap.className="gem-thumb";
      const img=new Image();
      img.src=item.url;img.alt=item.file.name;
      const rm=document.createElement("button");
      rm.type="button";rm.textContent="×";rm.title="移除 "+item.file.name;
      rm.onclick=()=>{
        URL.revokeObjectURL(item.url);
        datasetFiles=datasetFiles.filter(x=>x!==item);
        renderDataset();
      };
      wrap.append(img,rm);
      const sample=document.createElement("div");
      sample.className="gem-sample";
      const caption=document.createElement("input");
      caption.maxLength=500;
      caption.placeholder="可选，描述动作、表情和场景";
      caption.setAttribute("aria-label",item.file.name+" 的描述");
      caption.value=item.caption;
      caption.oninput=()=>{item.caption=caption.value;};
      sample.append(wrap,caption);
      nodes.push(sample);
    }
    if(datasetFiles.length){
      const info=document.createElement("small");
      info.textContent=`已选 ${datasetFiles.length} / 80 张（可继续追加）`;
      const clear=document.createElement("button");
      clear.type="button";clear.className="plain";clear.textContent="清空";
      clear.onclick=()=>{
        datasetFiles.forEach(x=>URL.revokeObjectURL(x.url));
        datasetFiles=[];
        renderDataset();
      };
      nodes.push(info,clear);
    }
    el("Thumbs").replaceChildren(...nodes);
    updateGemSummary();
  }
  function updateGemSummary(){
    if(!el("SumName")) return;
    const name=el("Name").value.trim(),trig=el("Trigger").value.trim(),n=datasetFiles.length;
    el("SumName").textContent=name||"未填写";
    el("SumTrigger").textContent=trig||"未填写";
    el("SumImages").textContent=n+" 张";
    el("SumRes").textContent=el("Res").value+" × "+el("Res").value;
    el("SumSteps").textContent=el("TrainSteps").value+" 步";
    el("SumRankLr").textContent=el("Rank").value+" · "+el("LR").value;
    if(!n) el("Next").textContent="先选择 10 至 20 张训练图片，再填写模型名和触发词。";
    else if(!name||!trig) el("Next").textContent="请填写模型名和触发词，填完即可开始训练。";
    else el("Next").textContent=`已就绪：${n} 张图 · ${el("TrainSteps").value} 步 · ${el("Res").value}px，点击下方红色按钮开始训练。`;
  }
  for(const id of ["Name","Trigger","TrainSteps","Res","Rank","LR"]){
    el(id).addEventListener("input",updateGemSummary);
    el(id).addEventListener("change",updateGemSummary);
  }
  updateGemSummary();
  el("Dataset").onchange=()=>{
    const picked=Array.from(el("Dataset").files||[]);
    el("Dataset").value="";
    const seen=new Set(datasetFiles.map(x=>x.key));
    for(const f of picked){
      if(datasetFiles.length>=80) break;
      const key=`${f.name}|${f.size}|${f.lastModified}`;
      if(seen.has(key)) continue;
      seen.add(key);
      const caption=el("FilenameCaption").checked ? filenameCaption(f) : "";
      datasetFiles.push({file:f,url:URL.createObjectURL(f),key,caption});
    }
    renderDataset();
  };
  async function sendImage(c,rect){
    if(rect){
      const cut=document.createElement("canvas");cut.width=rect[2];cut.height=rect[3];
      cut.getContext("2d").drawImage(c,...rect,0,0,cut.width,cut.height);c=cut;
    }
    let data;
    for(const q of [.94,.85,.7,.5]){
      data=c.toDataURL("image/jpeg",q).split(",")[1];
      if(data.length<2000000)break;
    }
    if(!data||data.length>2000000) throw Error("图片过大，请缩小后再试");
    return (await postJSON("/api/gem/upload",{data})).id;
  }
  function disable(b){for(const k of ["Train","Setup","Start"])el(k).disabled=b}
  async function submit(action){
    if(uploading)return;
    uploading=true;disable(true);++version;clearTimeout(timer);
    el("Feedback").classList.remove("idle");
    try{
      el("Msg").textContent="正在准备…";
      await action();
      uploading=false;poll();
    }catch(e){
      uploading=false;disable(false);el("Msg").textContent=e.message;el("Msg").style.color="var(--danger)";timer=setTimeout(poll,12000);
    }
  }
  el("Setup").onclick=()=>submit(()=>postJSON("/api/gem/install",{}));
  el("Form").onsubmit=e=>{
    e.preventDefault();
    submit(async()=>{
      const ref=reference?await sendImage(reference,crop):"";
      let prompt=el("Prompt").value.trim();
      if(el("AutoQuality").checked && prompt && !/masterpiece|delicate thin lineart|anime coloring/i.test(prompt)){
        prompt="masterpiece, best quality, anime illustration, delicate thin lineart, fine lines, clean anime coloring, natural lighting, "+prompt;
      }
      await postJSON("/api/gem/start",{prompt,negative:el("Neg").value,size:el("Size").value,
        steps:Number(el("Steps").value),cfg:Number(el("Cfg").value),seed:el("Seed").value===""?-1:Number(el("Seed").value),
        reference:ref,denoise:Number(el("Denoise").value),lora:el("Lora").value,weight:Number(el("Weight").value),
        upscale:Number(el("Upscale").value)||1,count:Number(el("Count").value)||1});
    });
  };
  el("TrainForm").onsubmit=e=>{
    e.preventDefault();
    submit(async()=>{
      const files=datasetFiles.map(x=>x.file),captions=datasetFiles.map(x=>x.caption.trim()),images=[];
      if(!files.length||files.length>80)throw Error("请选择 1 到 80 张图片");
      for(const f of files){
        el("Msg").textContent="上传训练图片 "+(images.length+1)+" / "+files.length;
        images.push(await sendImage(await scaled(f)));
      }
      await postJSON("/api/gem/train",{images,captions,name:el("Name").value,trigger:el("Trigger").value.trim(),steps:Number(el("TrainSteps").value),resolution:Number(el("Res").value),rank:Number(el("Rank").value),lr:Number(el("LR").value)});
    });
  };
  el("Stop").onclick=async()=>{el("Stop").disabled=true;try{await postJSON("/api/gem/stop",{});poll()}catch(e){el("Msg").textContent=e.message;el("Stop").disabled=false}};
  let filesSig="",lorasFileSig="",filesVersion=0;
  window.refreshGemFiles=async()=>{
    const version=++filesVersion;
    try {
      const row=await (await request("/api/gem/status?all_images=true",{cache:"no-store"})).json();
      if(version!==filesVersion)return;
      if(row.mode==="install"&&row.state==="running"&&byId("installBanner").hidden){byId("installBanner").hidden=false;poll()}
      const loraItems=row.lora_items||[];
      gemFileCount=(row.count||0)+loraItems.length;updateFileCount();

      const lSec=byId("gemLorasSection"),lList=byId("gemLoraList");
      if(lSec&&lList){
        lSec.hidden=!loraItems.length;
        byId("gemLoraSummary").textContent=loraItems.length+" 个 · "+loraItems.reduce((s,o)=>s+Number(o.size_mb||0),0).toFixed(1)+" MB";
        const lKey=JSON.stringify(loraItems);
        if(lKey!==lorasFileSig){
          lorasFileSig=lKey;
          lList.replaceChildren();
          for(const o of loraItems){
            const item=document.createElement("div");
            item.className="out-row";
            item.innerHTML=`<label class="chk-label">${pickBox("gemlora",o.name,false)}<span><b>${escapeHtml(o.name)}</b><span class="model-tag tag-gem">Anima-Gem</span><br><small>${escapeHtml(o.size_mb)} MB · ${escapeHtml(o.mtime)}</small></span></label>
              <div class="line"><button class="btn btn-soft btn-sm" data-use>用于出图</button>${downloadLink("/api/gem/lora/"+encodeURIComponent(o.name),o.name)}<button class="btn btn-sm" data-rename>重命名</button><button class="btn btn-sm btn-danger" data-delete>删除</button></div>`;
            item.querySelector("[data-use]").onclick=()=>{
              training=false;try{sessionStorage.setItem("gem_mode","draw")}catch{}
              switchTab("gem");display();el("Lora").value=o.name;el("Prompt").focus();
            };
            item.querySelector("[data-rename]").onclick=()=>renameFile("gemlora",o.name);
            item.querySelector("[data-delete]").onclick=async()=>{
              if(!await ask("永久删除 Anima-Gem LoRA「"+o.name+"」？请先保存需要的文件。"))return;
              try{await postJSON("/api/gem/loras/batch_delete",{filenames:[o.name]});lorasFileSig="";modelsSig="";await window.refreshGemFiles();poll(true)}
              catch(e){showToast(e.message)}
            };
            lList.append(item);
          }
          reconcile("gemlora",loraItems);
        }
      }
      const key=JSON.stringify(row.images);
      if(key===filesSig)return;
      filesSig=key;
      el("FileCount").textContent=(row.count||0)+" 张";
      const grid=el("FileImages");grid.replaceChildren();
      if(!(row.count||0))grid.innerHTML=empty("还没有 Anima-Gem 图片","去生成","gem");
      for(const name of row.images) {
        const card=document.createElement("div"),url=imageURL(name);
        card.className="gal-item";
        const title=name.includes("--")?name.split("--")[0]+".png":name;
        card.innerHTML=`${pickBox("gemimg",name)}
          <a target="_blank" rel="noopener" href="${url}"><img loading="lazy" src="${url}" alt="${escapeHtml(title)}"></a>
          <div class="gal-foot"><strong>${escapeHtml(title)}</strong>
          <div class="line"><button class="btn btn-soft btn-sm" data-reuse>复用参数</button>${downloadLink(url,title)}
          <button class="btn btn-sm" data-rename>重命名</button><button class="btn btn-sm btn-danger" data-delete>删除</button></div></div>`;
        card.querySelector("[data-reuse]").onclick=async()=>{
          training=false;switchTab("gem");display();await reuseSettings(name);
        };
        card.querySelector("[data-rename]").onclick=()=>renameFile("gemimg",name);
        card.querySelector("[data-delete]").onclick=async()=>{
          if(!await ask("永久删除图片「"+title+"」？请先保存需要的文件。"))return;
          try {await postJSON("/api/gem/images/batch_delete",{filenames:[name]});await window.refreshGemFiles()}
          catch(e){showToast(e.message)}
        };
        grid.append(card);
      }
      reconcile("gemimg",row.images.map(name=>({name})));
    }catch(e){if(!byId("paneFiles").hidden) showToast(e.message)}
  };
  new MutationObserver(()=>{if(!byId("paneFiles").hidden)window.refreshGemFiles()}).observe(byId("paneFiles"),{attributes:true,attributeFilter:["hidden"]});
  window.refreshGemFiles();
  const pane=byId("paneGem");
  new MutationObserver(poll).observe(pane,{attributes:true,attributeFilter:["hidden"]});
  if(location.protocol==="https:"&&location.port!=="6006") byId("proLink").hidden=true;
  if(location.hash==="#anima")switchTab("gem");
  window.addEventListener("hashchange",()=>{if(location.hash==="#anima") switchTab("gem")});
  poll(true);
})();
