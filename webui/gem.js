(() => {
  const el=id=>document.getElementById("gem"+id);
  el("Neg").value="worst quality, low quality, score_1, score_2, score_3, artist name, blurry, jpeg artifacts, chromatic aberration, watermark, signature, text, sketch, monochrome, greyscale, unfinished, draft, flat white background, thick outlines, heavy lineart, bold lines, dark outlines, comic outlines, 3d, cgi, 2.5d, semi-realistic, photorealistic, plastic skin, bad anatomy, bad hands, extra fingers, fused fingers, missing fingers, mutated hands, deformed eyes";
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
      for(const field of ["Prompt","Neg","Size","Steps","Cfg","Seed","Weight","Lora","Denoise","Upscale","RefEngine","SnapMode","SnapStrength","SnapStrength2","SnapFidelity"]){
        if(row[field]!==undefined&&row[field]!==null) el(field).value=row[field];
      }
      el("Denoise").oninput();el("Remove").click();el("SnapTwo").checked=!!row.SnapTwo;updateRefMode();
      renderArtistChips();
      const refNote=row.hadReference?"已复用参数，请重新上传原参考图"+(row.SnapTwo?"（双人模式需上传两张）":Number(row.SnapReferences)>1?"（本次使用了两张）":"")+"。":"已填入这张图的参数。清空种子即可随机生成。";
      el("Msg").textContent=refNote;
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
    } catch(e){
      el("Msg").textContent=e.message;
      el("Feedback").classList.remove("idle");
      if(!ready) el("Install").hidden=false;
    }
    finally{if(v===version) timer=setTimeout(poll,wait)}
  }
  window.refreshGemStatus=()=>poll(true);
  let ready=false,training=false,uploading=false,modelsSig="",reference=null,reference2=null,crop=null,origin=null;
  const SNAP_HINTS={
    cs:"提示词只写场景、动作、构图与光线；角色外貌和画风由参考图提供。1.00 为训练默认强度，向上更贴近参考，向下给提示词更多自由。",
    char:"提示词写场景；角色来自参考图，画风由底模和你的画风词决定（可用 @画师）。Strength 向上更像参考图，向下更自由。",
    style:"提示词要写角色和场景；只取参考图的线条、上色与光影，参考图里的人物不会带入。Strength 可从 1.00 往下试（如 0.35–0.8）。",
  };
  function updateRefMode(){
    const engine=el("RefEngine").value,mode=el("SnapMode").value,snap=engine==="snapref";
    el("SnapOpts").hidden=!snap;el("RedrawOpts").hidden=snap;
    el("SnapMode").disabled=!snap;
    el("SnapStrengthOut").textContent=Number(el("SnapStrength").value).toFixed(2);
    el("SnapStrength2Out").textContent=Number(el("SnapStrength2").value).toFixed(2);
    el("SnapFidelityOut").textContent=Number(el("SnapFidelity").value).toFixed(2);
    el("SnapHint").textContent=SNAP_HINTS[mode]||SNAP_HINTS.cs;
    if(mode==="style") el("SnapTwo").checked=false;
    el("SnapTwo").disabled=mode==="style"||!reference2;
    el("Ref2Label").textContent=el("SnapTwo").checked?"第二位角色 · 双人模式下两张参考图各是一位不同角色":mode==="style"?"第二张画风参考图 · 同一画师的另一张画（选填）":"第二张参考图 · 同一角色的另一视角（选填）";
    const snapActive=snap&&!!reference&&(Number(el("SnapStrength").value)>0||(!!reference2&&Number(el("SnapStrength2").value)>0));
    el("SamplerNote").textContent=snapActive?"Euler · simple（SnapRef v3 推荐调度；参考强度为 0 时按普通文生图）":"Euler · sgm_uniform";
  }
  function clearSecond(){
    reference2=null;el("File2").value="";el("Ref2Box").hidden=true;el("AddRef2").hidden=false;
  }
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
        const held=trigger?new RegExp("(^|[\\s,，])"+trigger.replace(/[.*+?^${}()|[\]\\]/g,"\\$&")+"($|[\\s,，])","i"):null;
        if(trigger&&name.startsWith(el("Name").value+"-")&&!held.test(el("Prompt").value))
          el("Prompt").value=trigger+", "+el("Prompt").value;
        renderArtistChips();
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
  // —— @艺术家画风标签：Anima 模型必须写成 @画师名 才会换画风 ——
  const artistState={list:null,loading:null,items:[],index:-1,start:-1,end:-1,composing:false,menuVersion:0,byFirst:null,byTag:null,weights:["0.6","0.8","1.0","1.2","1.4"]};
  const ARTIST_SCAN=/(^|[^A-Za-z0-9_@])((?:\(\s*)?@[A-Za-z0-9][A-Za-z0-9_'\-]*(?:[ \t]*\([^()\n]{0,40}\))?)(?:\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*\))?/g;
  function normalizeArtistTag(raw){
    const text=String(raw||"").trim().replace(/^\(+/,"");
    return ("@"+text.replace(/^@+/,"").replace(/_/g," ")).replace(/\s+/g," ").trim().toLowerCase();
  }
  function artistIndex(list){
    if(artistState.byFirst&&artistState.byTag) return;
    const byFirst=new Map(),byTag=new Map();
    for(const item of list){
      byTag.set(item.tag,item);
      const first=item.tag.split(" ")[0];
      if(!byFirst.has(first)) byFirst.set(first,[]);
      byFirst.get(first).push(item);
    }
    artistState.byFirst=byFirst;artistState.byTag=byTag;
  }
  async function loadArtists(){
    if(artistState.list) return artistState.list;
    if(!artistState.loading){
      artistState.loading=request("/api/gem/artists").then(res=>res.json()).then(data=>{
        const rows=Array.isArray(data.artists)?data.artists:[];
        artistState.list=rows.map(item=>({
          name:String(item.name||item.tag||""),
          tag:normalizeArtistTag(item.tag||item.name||""),
          posts:Number(item.posts)||0
        })).filter(item=>item.tag.length>1);
        artistState.byFirst=null;artistState.byTag=null;
        artistIndex(artistState.list);
        return artistState.list;
      }).catch(error=>{artistState.loading=null;throw error;});
    }
    return artistState.loading;
  }
  function artistMatches(query){
    const list=artistState.list||[];
    const q=String(query||"").replace(/^@+/,"").replace(/_/g," ").trim().toLowerCase().replace(/\s+/g," ");
    const words=q.split(" ").filter(Boolean);
    if(!words.length) return list.slice(0,80);
    const scored=[];
    for(const item of list){
      const tag=item.tag.slice(1),name=item.name.toLowerCase();
      if(!words.every(word=>tag.includes(word)||name.includes(word))) continue;
      let score=0;
      if(tag.startsWith(q)||name.startsWith(q)) score-=2;
      else if(tag.split(/[\s(]/)[0].startsWith(words[0])) score-=1;
      scored.push([score,item]);
    }
    scored.sort((a,b)=>a[0]-b[0]||b[1].posts-a[1].posts);
    return scored.slice(0,80).map(pair=>pair[1]);
  }
  function extendKnownArtist(text,end,tag){
    const candidates=(artistState.byFirst||new Map()).get(tag.split(" ")[0]);
    if(!candidates) return null;
    const lower=text.toLowerCase();
    let best=null,bestEnd=end;
    for(const item of candidates){
      if(item.tag.length<=tag.length||!item.tag.startsWith(tag)) continue;
      const rest=item.tag.slice(tag.length);
      if(lower.slice(end,end+rest.length)!==rest) continue;
      if(/[A-Za-z0-9_]/.test(text[end+rest.length]||"")) continue;
      if(!best||item.tag.length>best.tag.length){best=item;bestEnd=end+rest.length;}
    }
    return best?{item:best,end:bestEnd}:null;
  }
  function parseArtists(text){
    const out=[],seen=new Set();
    if(!text||text.indexOf("@")<0) return out;
    artistIndex(artistState.list||[]);
    const scan=new RegExp(ARTIST_SCAN.source,"g");
    let match;
    while((match=scan.exec(text))){
      let tag=normalizeArtistTag(match[2]);
      if(tag.length<2) continue;
      let end=match.index+match[0].length;
      const known=extendKnownArtist(text,end,tag);
      if(known){tag=known.item.tag;end=known.end;}
      let weight=match[3]===undefined?1:Number(match[3]);
      // 带空格的名字可能不在同一段匹配里，例如 (@mika pikazo:1.2)
      if(match[3]===undefined&&match[2].startsWith("(")){
        const tail=text.slice(end).match(/^\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*\)/);
        if(tail){weight=Number(tail[1]);end+=tail[0].length;}
        else if(text[end]===")") end++;
      }
      if(seen.has(tag)) continue;
      seen.add(tag);
      const entry=artistState.byTag&&artistState.byTag.get(tag);
      out.push({tag,weight:Number.isFinite(weight)&&weight>0?weight:1,start:match.index+match[1].length,end,name:entry?entry.name:tag.slice(1)});
    }
    return out;
  }
  function renderArtistChips(){
    const box=el("ArtistChips");
    if(!box) return;
    const items=parseArtists(el("Prompt").value);
    const note=el("ArtistNote");
    if(!items.length){
      box.hidden=true;box.replaceChildren();
      note.textContent="在提示词里输入 @ 也能搜索；画师标签必须带 @ 才生效";
      return;
    }
    box.hidden=false;
    box.replaceChildren(...items.map(item=>{
      const chip=document.createElement("span");
      chip.className="artist-chip";
      const label=document.createElement("code");
      label.textContent=item.tag;label.title=item.name;
      const select=document.createElement("select");
      select.setAttribute("aria-label",item.tag+" 权重");
      const weights=[...artistState.weights];
      const current=Number.isInteger(item.weight)?item.weight.toFixed(1):String(item.weight);
      if(!weights.includes(current)) weights.push(current);
      for(const w of weights) select.add(new Option(w, w));
      select.value=current;
      select.onchange=()=>setArtistWeight(item,Number(select.value));
      const remove=document.createElement("button");
      remove.type="button";remove.textContent="×";remove.title="移除 "+item.tag;
      remove.setAttribute("aria-label","移除 "+item.tag);
      remove.onclick=()=>removeArtist(item);
      chip.append(label,select,remove);
      return chip;
    }));
    note.textContent=items.length>2?"当前 "+items.length+" 位艺术家，建议 1–2 位画风更稳定":"已选 "+items.length+" 位艺术家 · 建议 1–2 位，权重 0.7–1.2";
  }
  function setArtistWeight(item,weight){
    const field=el("Prompt"),value=field.value;
    if(item.start<0||item.end>value.length||item.end<item.start) return renderArtistChips();
    const formatted=weight===1?item.tag:"("+item.tag+":"+weight+")";
    field.value=value.slice(0,item.start)+formatted+value.slice(item.end);
    const caret=item.start+formatted.length;
    field.focus();field.setSelectionRange(caret,caret);
    renderArtistChips();
  }
  function removeArtist(item){
    const field=el("Prompt"),value=field.value;
    if(item.start<0||item.end>value.length||item.end<item.start) return;
    let before=value.slice(0,item.start),after=value.slice(item.end);
    if(/^[ \t]*[,，;；]/.test(after)) after=after.replace(/^[ \t]*[,，;；][ \t]*/,"");
    else if(/[ \t]*[,，;；][ \t]*$/.test(before)) before=before.replace(/[ \t]*[,，;；][ \t]*$/,"");
    let next=(before+after).replace(/[ \t]*,[ \t]*(?=[,，;；])/g,"").replace(/^[ \t]*,+[ \t]*/,"").replace(/[ \t]*,+[ \t]*$/,"").trim();
    next=next.replace(/[ \t]{2,}/g," ");
    field.value=next;
    const caret=Math.min(before.length,next.length);
    field.focus();field.setSelectionRange(caret,caret);
    renderArtistChips();
  }
  function insertArtist(tag){
    const field=el("Prompt"),clean=normalizeArtistTag(tag);
    if(clean.length<2) return;
    const value=field.value;
    if(parseArtists(value).some(item=>item.tag===clean)){
      el("ArtistNote").textContent=clean+" 已经在提示词里了";
      field.focus();return;
    }
    let start=field.selectionStart??value.length,end=field.selectionEnd??start;
    let before=value.slice(0,start),after=value.slice(end);
    const typing=before.match(/(^|[^A-Za-z0-9_@])@[A-Za-z0-9_'\-]*$/);
    if(typing){
      // 正在输入的半截 @名字 直接替换；已完整的艺术家标签保留，另行追加。
      const spot=before.length-typing[0].length+typing[1].length;
      const hit=parseArtists(value).find(item=>item.start===spot&&item.end>=before.length);
      if(!hit||!artistState.byTag||!artistState.byTag.has(hit.tag)){
        before=before.slice(0,before.length-typing[0].length)+typing[1];
        start=before.length;
      }
    }
    const trimmed=after.replace(/^[ \t]+/,"");
    const pre=/^\s*$/.test(before)||/[\s,，;；(（]$/.test(before)?"":", ";
    const post=trimmed&&!/^[\s,，;；]/.test(trimmed)?", ":"";
    const insert=pre+clean+post;
    const next=before+insert+trimmed;
    if(next.length>4000){el("ArtistNote").textContent="提示词已达 4000 字上限，无法再插入艺术家";return;}
    field.value=next;
    const caret=before.length+pre.length+clean.length;
    closeArtistMenu();
    field.focus();field.setSelectionRange(caret,caret);
    renderArtistChips();
  }
  function closeArtistMenu(){
    artistState.menuVersion++;
    const menu=el("ArtistMenu");
    if(menu.hidden) return;
    menu.hidden=true;menu.replaceChildren();
    artistState.items=[];artistState.index=-1;artistState.start=-1;artistState.end=-1;
    el("Prompt").removeAttribute("aria-activedescendant");
  }
  function syncArtistMenu(){
    const options=Array.from(el("ArtistMenu").children);
    options.forEach((button,index)=>{
      const active=index===artistState.index;
      button.setAttribute("aria-selected",active?"true":"false");
      if(active&&button.scrollIntoView) button.scrollIntoView({block:"nearest"});
    });
    const active=options[artistState.index];
    if(active) el("Prompt").setAttribute("aria-activedescendant",active.id);
    else el("Prompt").removeAttribute("aria-activedescendant");
  }
  function artistOptionMain(item){
    const span=document.createElement("span");
    const strong=document.createElement("strong");strong.textContent=item.name||item.tag.slice(1);
    const code=document.createElement("code");code.textContent=item.tag;
    span.append(strong,code);
    return span;
  }
  async function openArtistMenu(query,start,end){
    const version=++artistState.menuVersion;
    let list;
    try{list=await loadArtists();}catch{return;}
    if(version!==artistState.menuVersion) return;
    const field=el("Prompt");
    if(document.activeElement!==field||field.selectionStart!==end||field.selectionEnd!==end) return;
    const menu=el("ArtistMenu");
    let matches=artistMatches(query);
    if(!matches.length&&query){
      matches=[{name:"使用自定义标签",tag:normalizeArtistTag(query),posts:0}];
    }
    artistState.items=matches;artistState.index=matches.length?0:-1;
    artistState.start=start;artistState.end=end;
    if(!matches.length){menu.hidden=true;menu.replaceChildren();return;}
    menu.replaceChildren(...matches.map((item,index)=>{
      const button=document.createElement("button");
      button.type="button";button.className="artist-opt";button.id="gemArtistOpt"+index;
      button.setAttribute("role","option");
      button.append(artistOptionMain(item));
      if(item.posts){
        const posts=document.createElement("small");
        posts.textContent=item.posts.toLocaleString("en-US")+" 帖";
        button.append(posts);
      }
      button.onpointerdown=event=>{event.preventDefault();chooseArtist(index);};
      button.onmouseenter=()=>{if(artistState.index!==index){artistState.index=index;syncArtistMenu();}};
      return button;
    }));
    menu.hidden=false;
    syncArtistMenu();
  }
  function chooseArtist(index){
    const item=artistState.items[index],field=el("Prompt");
    if(!item||artistState.start<0||artistState.end<artistState.start||artistState.end>field.value.length){closeArtistMenu();return;}
    const value=field.value,start=artistState.start,end=artistState.end;
    const before=value.slice(0,start),after=value.slice(end).replace(/^[ \t]+/,"");
    const sep=after&&!/^[\s,，;；]/.test(after)?", ":"";
    const next=before+item.tag+sep+after;
    if(next.length>4000){el("ArtistNote").textContent="提示词已达 4000 字上限";closeArtistMenu();return;}
    field.value=next;
    const caret=start+item.tag.length+sep.length;
    closeArtistMenu();
    field.focus();field.setSelectionRange(caret,caret);
    renderArtistChips();
  }
  function updateArtistMenuFromCaret(){
    const field=el("Prompt");
    if(field.selectionStart!==field.selectionEnd){closeArtistMenu();return;}
    const pos=field.selectionStart,before=field.value.slice(0,pos);
    const match=before.match(/(^|[^A-Za-z0-9_@])@([A-Za-z0-9_'\-]{0,40})$/);
    if(!match){closeArtistMenu();return;}
    const query=match[2],start=pos-query.length-1;
    openArtistMenu(query,start,pos);
  }
  async function renderArtistPanel(query){
    const list=el("ArtistList");
    let artists;
    try{artists=await loadArtists();}catch(error){
      const empty=document.createElement("div");
      empty.className="artist-empty";empty.textContent="艺术家名单暂时不可用："+error.message;
      list.replaceChildren(empty);return;
    }
    const matches=artistMatches(query);
    if(!matches.length){
      const empty=document.createElement("div");
      empty.className="artist-empty";
      empty.textContent=query.trim()?"没有匹配的艺术家，按回车直接插入 "+normalizeArtistTag(query):"没有可用的艺术家标签";
      list.replaceChildren(empty);return;
    }
    list.replaceChildren(...matches.map(item=>{
      const button=document.createElement("button");
      button.type="button";button.setAttribute("role","option");
      const name=document.createElement("b");name.textContent=item.name||item.tag.slice(1);
      const tag=document.createElement("span");tag.textContent=item.tag;
      const posts=document.createElement("small");
      posts.textContent=item.posts?item.posts.toLocaleString("en-US")+" 个 Danbooru 帖子":"自定义标签";
      button.append(name,tag,posts);
      button.onclick=()=>insertArtist(item.tag);
      return button;
    }));
  }
  function setArtistPanel(open){
    const panel=el("ArtistPanel");
    panel.hidden=!open;
    el("ArtistBtn").setAttribute("aria-expanded",open?"true":"false");
    if(open){
      closeArtistMenu();
      el("ArtistSearch").value="";
      renderArtistPanel("");
      el("ArtistSearch").focus();
    }
  }
  el("ArtistBtn").onclick=()=>setArtistPanel(el("ArtistPanel").hidden);
  el("ArtistSearch").addEventListener("input",()=>renderArtistPanel(el("ArtistSearch").value));
  el("ArtistSearch").addEventListener("keydown",event=>{
    if(event.key==="Enter"){
      event.preventDefault();
      const query=el("ArtistSearch").value.trim();
      if(!query) return;
      const matches=artistMatches(query);
      insertArtist(matches.length?matches[0].tag:normalizeArtistTag(query));
    } else if(event.key==="Escape"){
      setArtistPanel(false);el("Prompt").focus();
    }
  });
  el("Prompt").addEventListener("input",()=>{
    renderArtistChips();
    if(artistState.composing) return;
    updateArtistMenuFromCaret();
  });
  el("Prompt").addEventListener("compositionstart",()=>{artistState.composing=true;});
  el("Prompt").addEventListener("compositionend",()=>{artistState.composing=false;updateArtistMenuFromCaret();});
  el("Prompt").addEventListener("click",updateArtistMenuFromCaret);
  el("Prompt").addEventListener("blur",()=>setTimeout(()=>{
    // 失焦后又立刻回到输入框时，不要关掉刚打开的新候选。
    if(document.activeElement!==el("Prompt")) closeArtistMenu();
  },150));
  el("Prompt").addEventListener("keydown",event=>{
    if((event.metaKey||event.ctrlKey)&&event.key==="Enter"&&!el("Start").disabled&&!el("Start").hidden){
      event.preventDefault();
      el("Form").requestSubmit();
      return;
    }
    if(el("ArtistMenu").hidden) return;
    const total=artistState.items.length;
    if(event.key==="ArrowDown"||event.key==="ArrowUp"){
      if(!total) return;
      event.preventDefault();
      artistState.index=(artistState.index+(event.key==="ArrowDown"?1:total-1))%total;
      syncArtistMenu();
    } else if((event.key==="Enter"||event.key==="Tab")&&artistState.index>=0&&!event.isComposing){
      event.preventDefault();
      chooseArtist(artistState.index);
    } else if(event.key==="Escape"){
      event.preventDefault();
      closeArtistMenu();
    }
  });
  renderArtistChips();
  loadArtists().then(()=>renderArtistChips()).catch(()=>{});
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
    const s=Math.min(r.width/canvas.width,r.height/canvas.height);
    const dw=canvas.width*s,dh=canvas.height*s,ox=(r.width-dw)/2,oy=(r.height-dh)/2;
    const clamp=n=>Math.min(1,Math.max(0,n));
    return [clamp((e.clientX-r.left-ox)/dw)*canvas.width,clamp((e.clientY-r.top-oy)/dh)*canvas.height];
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
  el("RefEngine").onchange=el("SnapMode").onchange=el("SnapTwo").onchange=updateRefMode;
  el("SnapStrength").oninput=el("SnapStrength2").oninput=el("SnapFidelity").oninput=updateRefMode;
  el("AddRef2").onclick=()=>el("File2").click();
  el("Remove2").onclick=()=>{clearSecond();el("SnapTwo").checked=false;updateRefMode();el("Msg").textContent="已移除第二张参考图。";};
  el("File2").onchange=async()=>{
    try {
      const file=el("File2").files[0];
      if(!file)return;
      reference2=await scaled(file);
      el("Ref2Preview").src=reference2.toDataURL("image/jpeg",.86);
      el("Ref2Box").hidden=false;el("AddRef2").hidden=true;
      updateRefMode();
      el("Msg").textContent="已添加第二张参考图。";
    } catch(e) {
      clearSecond();el("SnapTwo").checked=false;updateRefMode();
      el("Msg").textContent=e.message;
    }
  };
  el("Remove").onclick=()=>{
    reference=null;crop=null;el("File").value="";clearSecond();
    el("RefPanel").hidden=el("Remove").hidden=true;el("SnapTwo").checked=false;
    updateRefMode();
  };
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
      clearSecond();updateRefMode();
      el("RefPanel").hidden=el("Remove").hidden=false;
    }catch(e){el("Remove").click();el("Msg").textContent=e.message}
  };
  updateRefMode();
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
      const engine=el("RefEngine").value,snapMode=el("SnapMode").value;
      const ref=reference?await sendImage(reference,crop):"";
      const ref2=engine==="snapref"&&reference2?await sendImage(reference2,null):"";
      let prompt=el("Prompt").value.trim();
      if(el("AutoQuality").checked && prompt && !/masterpiece|score_7/i.test(prompt)){
        // SnapRef 角色与画风 / 仅画风模式由参考图决定线条和上色，只补基础画质词，避免通用画风词把参考画风冲淡。
        const snapOn=engine==="snapref"&&!!reference&&(Number(el("SnapStrength").value)>0||(!!reference2&&Number(el("SnapStrength2").value)>0));
        const keepReferenceStyle=snapOn&&(snapMode==="cs"||snapMode==="style");
        const quality=keepReferenceStyle?"masterpiece, best quality, score_7, safe, ":"masterpiece, best quality, score_7, safe, anime illustration, delicate thin lineart, fine lines, clean anime coloring, natural lighting, ";
        prompt=quality+prompt;
      }
      await postJSON("/api/gem/start",{prompt,negative:el("Neg").value,size:el("Size").value,
        steps:Number(el("Steps").value),cfg:Number(el("Cfg").value),seed:el("Seed").value===""?-1:Number(el("Seed").value),
        reference:ref,reference_2:ref2,ref_engine:engine,snap_mode:snapMode,
        snap_strength:Number(el("SnapStrength").value),snap_strength_2:Number(el("SnapStrength2").value),
        snap_fidelity:Number(el("SnapFidelity").value),
        snap_two:engine==="snapref"&&snapMode!=="style"&&!!reference2&&el("SnapTwo").checked,
        denoise:Number(el("Denoise").value),lora:el("Lora").value,weight:Number(el("Weight").value),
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
        lSec.hidden=false;
        byId("gemLoraSummary").textContent=loraItems.length+" 个 · "+loraItems.reduce((s,o)=>s+Number(o.size_mb||0),0).toFixed(1)+" MB";
        const lKey=JSON.stringify(loraItems);
        if(lKey!==lorasFileSig){
          lorasFileSig=lKey;
          lList.replaceChildren();
          if(!loraItems.length){
            const none=document.createElement("p");
            none.className="files-empty-hint";
            none.textContent="还没有 Anima-Gem LoRA，点右上角「上传 LoRA」添加。";
            lList.append(none);
          }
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
          <div class="gal-foot"><strong title="${escapeHtml(title)}">${escapeHtml(title)}</strong>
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
