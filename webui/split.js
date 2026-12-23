/* Local analysis only. Map every proposal back to source coordinates before export. */
function sheetAnalysis(image) {
  const scale=Math.min(1,1920/Math.max(image.width,image.height));
  const w=Math.round(image.width*scale), h=Math.round(image.height*scale);
  const c=document.createElement("canvas");
  c.width=w;c.height=h;
  const ctx=c.getContext("2d",{willReadFrequently:true});
  ctx.fillStyle="white";ctx.fillRect(0,0,w,h);
  ctx.drawImage(image,0,0,w,h);
  const pixels=ctx.getImageData(0,0,w,h).data;
  const gray=new Uint8Array(w*h), skin=new Uint8Array(w*h);
  for(let i=0;i<gray.length;i++){
    const [r,g,b]=[pixels[4*i],pixels[4*i+1],pixels[4*i+2]];
    gray[i]=(r+2*g+b)/4;
    skin[i]=r>135&&r-g>8&&r-b>12&&g>=b-8&&r-g<115&&g>78;
  }
  // 4-neighbour flood fill, including objects that touch the sheet boundary.
  function components(mask,minimum){
    const stack=new Int32Array(w*h),out=[];
    for(let i=0;i<mask.length;i++){
      if(!mask[i])continue;
      let top=0,x=w,y=h,r=0,b=0,count=0;
      const push=p=>{if(mask[p]){stack[top++]=p;mask[p]=0;}};
      push(i);
      while(top){
        const p=stack[--top],a=p%w,d=Math.floor(p/w);
        count++;x=Math.min(x,a);y=Math.min(y,d);r=Math.max(r,a+1);b=Math.max(b,d+1);
        if(a)push(p-1);if(a+1<w)push(p+1);
        if(d)push(p-w);if(d+1<h)push(p+w);
      }
      if(count>=minimum)out.push({x,y,r,b,count});
    }
    return out;
  }
  const minimum=Math.max(16,Math.floor(w*h*.0005));
  const dark=components(gray.map(g=>g<106),minimum);
  const faces=components(skin.slice(),minimum);
  const width=a=>a.r-a.x,height=a=>a.b-a.y,mid=a=>(a.x+a.r)/2;
  const clamp=(v,l,r)=>Math.max(l,Math.min(r,v));
  const anchors=dark.filter(a=>height(a)>width(a)*.37 && height(a)<width(a)*2.35 &&
    a.count>width(a)*height(a)*.15 && width(a)>=Math.min(w,h)*.044);
  // Match a face-sized warm patch to a hair silhouette. Uncertain regions stay available.
  function portrait(a) {
    const d=width(a);
    return faces.some(f=>f.y>=a.y+d*.08 && f.y<a.y+Math.min(height(a)*.9,d*.76) &&
      Math.abs(mid(f)-mid(a))<d*.36 && width(f)>d*.20 && width(f)<d*.96 &&
      height(f)>d*.13 && height(f)<d*1.52 && f.count>.012*d*d);
  }
  // Recover light hair / low contrast art from separate foreground islands.
  const bodies=components(gray.map(g=>g<229),minimum*4).filter(a=>height(a)>width(a)*.55&&width(a)>w*.025);
  const hits=anchors.filter(a=>portrait(a));
  for (const a of anchors) {
    // Tall, hair-covered views need to be reviewed even if there is no visible face.
    if(!hits.includes(a)&&a.y<height(a)*.25&&hits.some(m=>Math.abs(a.y-m.y)<width(m)*.22&&
        Math.abs(width(a)-width(m))<width(m)*.28&&Math.abs(mid(a)-mid(m))<width(m)*2.5)) hits.push({...a,back:true});
  }
  for (const a of bodies) {
    if(anchors.some(m=>mid(m)>a.x&&mid(m)<a.r&&m.y>=a.y-4&&m.y<a.b)) continue;
    if(faces.some(f=>f.y>=a.y+height(a)*.08&&f.y<a.y+height(a)*.46&&Math.abs(mid(f)-mid(a))<width(a)*.37&&
      f.b<a.b&&width(f)>width(a)*.17)) hits.push({...a,island:true});
  }
  const rects=[];
  function add(x,y,r,b,person){
    const l=Math.round(clamp(x,0,w)*image.width/w),t=Math.round(clamp(y,0,h)*image.height/h);
    const rw=Math.round(clamp(r,0,w)*image.width/w)-l,rh=Math.round(clamp(b,0,h)*image.height/h)-t;
    if(rw<32||rh<32)return;
    rects.push({x:l,y:t,w:rw,h:rh,person});
  }
  function valley(lo,hi,t,b,ideal){
    let best=Infinity,at=ideal;
    for(let i=Math.max(0,Math.ceil(lo));i<Math.min(hi,w);i++){
      let weight=Math.abs(i-ideal)*.22;
      for(let j=t;j<b;j+=2)if(gray[j*w+i]<226)weight++;
      if(weight<best){best=weight;at=i}
    }
    return at;
  }
  for(const a of hits.slice(0,60)){
    if(a.island){add(a.x-2,a.y-2,a.r+2,a.b+2,true);continue;}
    const d=width(a),cx=mid(a);
    const alone=bodies.find(q=>q.x<=a.x+2&&q.r>=a.r-2&&Math.abs(q.y-a.y)<6&&width(q)<d*2.7&&
       !hits.some(m=>m!==a&&mid(m)>q.x&&mid(m)<q.r&&m.y>=q.y-3&&m.y<q.b));
    const peers=anchors.filter(p=>p!==a&&Math.abs(p.y-a.y)<Math.min(d,width(p))*.56);
    const left=Math.max(0,...peers.filter(p=>p.r<=a.x+4).map(p=>p.r));
    const right=Math.min(w,...peers.filter(p=>p.x>=a.r-4).map(p=>p.x));
    let end=Math.min(h,...dark.filter(p=>p.y>a.y+Math.min(height(a)*.93,d*.87)&&
      p.r>cx-d*.32&&p.x<cx+d*.32&&width(p)>.52*d).map(p=>p.y));
    const isolated=alone && height(alone)>height(a)*1.12;
    const crowded=peers.some(p=>width(p)>1.45*d&&Math.abs(mid(p)-cx)<d*1.8);
    const full=!crowded&&height(a)>d*.56&&((isolated&&height(alone)>d*2.2) || (end-a.y>d*2.6 && (a.back||d<w*.13)));
    if(full)end=Math.min(h,...dark.filter(p=>p.y>a.y+1.6*d&&p.x<cx&&p.r>cx&&width(p)>.68*d).map(p=>p.y));
    if(isolated&&!full) end=Math.min(end,alone.b+3);
    if(!full)end=Math.min(end,a.y+Math.max(height(a)+3,d*1.97));
    const top=Math.max(0,a.y-Math.min(a.y<d*.12?a.y:d*.012,24));
    let l=valley(Math.max(left,a.x-d*.9),a.x,Math.floor(top),end,a.x-d*.08);
    let r=valley(a.r,Math.min(right,a.r+d*.9),Math.floor(top),end,a.r+d*.08);
    if(isolated&&!full){
      l=Math.max(left,alone.x-2);r=Math.min(right,alone.r+2);
    }
    if(crowded){l=a.x-d*.1;r=a.r+d*.06;end=Math.min(end,a.y+d*1.24)}
    if(!full&&height(a)>d*1.05)end=Math.min(end,a.b+2);
    if(!full&&d>w*.15&&height(a)<d&&right-a.r<d*.2&&right<w)end=Math.min(end,a.y+d*1.18);
    if(full&&end-a.y<d*4.5){
      l=Math.max(left,a.x-d*.075);r=Math.min(right,a.r+d*.075);
    }
    if(!full&&height(a)<d*.6){l=Math.max(a.x,l);r=Math.min(a.r,r)}
    add(Math.max(left,l),top,Math.min(right,r),end,!a.back&&height(a)>d*.56);
  }
  for(const a of bodies){
    if(rects.length>=70)break;
    if(width(a)*height(a)>w*h*.65||width(a)<Math.min(w,h)*.057)continue;
    if(rects.some(p=>{
      const dx=Math.max(0,Math.min(p.x+p.w,a.r/scale)-Math.max(p.x,a.x/scale));
      const dy=Math.max(0,Math.min(p.y+p.h,a.b/scale)-Math.max(p.y,a.y/scale));
      return dx*dy>.25*Math.min(p.w*p.h,width(a)*height(a)/scale**2);
    }))continue;
    add(a.x-2,a.y-2,a.r+2,a.b+2,false);
  }
  if(!rects.length)add(0,0,w,h,false);
  return rects;
}

(() => {
  const dialog=byId("splitDialog"), grid=byId("cutGrid"), view=byId("sheetCanvas");
  let source, cuts=[], replace=-1, drag, filename, project, exporting=false;
  function paint(box){
    const ctx=view.getContext("2d");
    ctx.drawImage(source,0,0,view.width,view.height);
    ctx.save();ctx.scale(view.width/source.width,view.height/source.height);
    const unit=source.width/(view.clientWidth||800);
    ctx.lineWidth=2*unit;ctx.font="bold "+(12*unit)+"px sans-serif";
    for(const [i,p] of cuts.entries()){
      ctx.strokeStyle=ctx.fillStyle=i===replace?"#d97012":p.selected?"#6246ea":"#606173aa";
      ctx.strokeRect(p.x,p.y,p.w,p.h);
      ctx.fillRect(p.x,p.y,24*unit,18*unit);
      ctx.fillStyle="white";ctx.fillText(String(i+1),p.x+4*unit,p.y+14*unit);
    }
    if(box){ctx.strokeStyle="#00aa87";ctx.strokeRect(box.x,box.y,box.w,box.h)}
    ctx.restore();
    const count=cuts.filter(p=>p.selected).length;
    setText("cutCount","已选 "+count+" / "+cuts.length+" 张 · "+project);
    byId("confirmCuts").disabled=!count||exporting;
  }
  function drawCrop(p,limit=Infinity){
    const canvas=document.createElement("canvas"),ratio=Math.min(1,limit/Math.max(p.w,p.h));
    canvas.width=Math.max(1,Math.round(p.w*ratio));canvas.height=Math.max(1,Math.round(p.h*ratio));
    canvas.getContext("2d").drawImage(source,p.x,p.y,p.w,p.h,0,0,canvas.width,canvas.height);
    return canvas;
  }
  function quality(p){
    // Native-pixel Laplacian energy, sampling evenly across the crop in bounded tiles.
    const tile=document.createElement("canvas"),ctx=tile.getContext("2d",{willReadFrequently:true});
    const n=Math.min(128,p.w,p.h);
    tile.width=tile.height=n;
    let sum=0;
    for(const u of [.25,.5,.75])for(const v of [.2,.45,.72]){
      ctx.drawImage(source,p.x+Math.round((p.w-n)*u),p.y+Math.round((p.h-n)*v),n,n,0,0,n,n);
      const a=ctx.getImageData(0,0,n,n).data;
      for(let y=1;y<n-1;y++)for(let x=1;x<n-1;x++){
        const i=(y*n+x)*4+1;
        sum+=(4*a[i]-a[i-4]-a[i+4]-a[i-4*n]-a[i+4*n])**2;
      }
    }
    const sharp=sum/(9*(n-2)**2);
    p.issue=Math.min(p.w,p.h)<180?"短边偏小":sharp<18?"可能模糊":"";
    p.recommended=!!p.person&&!p.issue;
    p.selected=p.manual||p.recommended;
  }
  function render(){
    grid.replaceChildren();
    cuts.forEach((p,i)=>{
      const card=document.createElement("div");
      card.className="cut";
      card.innerHTML=`<div class="line"><label><input type="checkbox"> ${i+1}</label><button class="plain">重框</button></div>
        <small>${p.w} × ${p.h} px</small><small class="${p.recommended?"":"caution"}">${p.manual?"手动":p.person?"人物候选":"物件或待确认"} · ${p.issue||"清晰度通过"}</small>`;
      const check=card.querySelector("input"),canvas=drawCrop(p,360);
      check.checked=!!p.selected;
      check.onchange=()=>{p.selected=check.checked;paint()};
      canvas.style.cursor="pointer";canvas.onclick=()=>check.click();
      card.querySelector("button").onclick=()=>{
        replace=i;setText("splitStatus","请在上方原图拖动，重新框选第 "+(i+1)+" 张。");
        view.scrollIntoView({block:"center"});paint();
      };
      card.insertBefore(canvas,card.querySelector("small"));grid.append(card);
    });
    paint();
  }
  function summary(){
    setText("splitStatus",source.width+" × "+source.height+" px · 在浏览器按色块、轮廓和肤色识别。请检查重叠、背面和浅色头发，确认后按原像素导出 PNG。");
  }
  byId("sheetInput").onchange=async e=>{
    const f=e.target.files[0];e.target.value="";
    if(!f)return;
    if(f.size>30*1024**2||!(/\.(png|jpe?g|bmp|webp)$/i.test(f.name)))return showToast("请选择 30 MB 以内的设定图");
    try {
      source=await createImageBitmap(f);
      if(source.width*source.height>40000000||Math.min(source.width,source.height)<32)throw Error("请使用 4000 万像素以内、短边至少 32 像素的图片");
      filename=f.name.replace(/\.[^.]+$/,"").slice(0,38);
      project=collectTrainPayload().project;
      cuts=sheetAnalysis(source);cuts.forEach(quality);
      const factor=Math.min(1,1800/Math.max(source.width,source.height));
      view.width=source.width*factor;view.height=source.height*factor;
      replace=-1;summary();dialog.showModal();render();dialog.scrollTop=0;
    } catch(err){source?.close();source=null;showToast("拆分失败，请检查图片。"+err.message)}
  };
  const point=e=>{
    const r=view.getBoundingClientRect();
    const s=Math.min(r.width/view.width,r.height/view.height);
    const dw=view.width*s,dh=view.height*s,ox=(r.width-dw)/2,oy=(r.height-dh)/2;
    return [Math.round(Math.max(0,Math.min(1,(e.clientX-r.left-ox)/dw))*source.width),
            Math.round(Math.max(0,Math.min(1,(e.clientY-r.top-oy)/dh))*source.height)];
  };
  function rect(e){
    const [x,y]=point(e),[a,b]=drag;
    return {x:Math.min(x,a),y:Math.min(y,b),w:Math.abs(x-a),h:Math.abs(y-b),manual:true};
  }
  view.onpointerdown=e=>{if(!exporting){drag=point(e);view.setPointerCapture(e.pointerId)}};
  view.onpointermove=e=>{if(drag)paint(rect(e))};
  view.onpointercancel=()=>{drag=null;paint()};
  view.onpointerup=e=>{
    if(!drag)return;
    const p=rect(e);drag=null;
    if(Math.min(p.w,p.h)<32){paint();return showToast("框选范围太小，请重新拖动")}
    quality(p);
    if(replace>=0)cuts[replace]=p;else cuts.push(p);
    replace=-1;summary();render();
  };
  byId("pickPeople").onclick=()=>{cuts.forEach(p=>p.selected=p.recommended);render()};
  byId("pickNone").onclick=()=>{cuts.forEach(p=>p.selected=false);render()};
  function resetDialog(){
    source?.close();source=null;drag=null;cuts=[];grid.replaceChildren();view.width=1;
  }
  dialog.oncancel=e=>{if(exporting)e.preventDefault()};
  dialog.onclose=()=>{if(!exporting)resetDialog()};
  byId("confirmCuts").onclick=async()=>{
    if(exporting||uploading||byId("dropzone").disabled||project!==collectTrainPayload().project)return showToast("请等任务结束并核对项目名");
    exporting=true;
    dialog.querySelectorAll("input,button").forEach(el=>el.disabled=true);
    try{
      const files=[];
      for(const [i,p] of cuts.entries()){
        if(!p.selected)continue;
        setText("cutCount","正在导出第 "+(files.length+1)+" 张…");
        const blob=await new Promise(resolve=>drawCrop(p).toBlob(resolve,"image/png"));
        if(!blob||blob.size>30*1024**2)throw Error("第 "+(i+1)+" 张导出失败或超过 30 MB，请缩小裁框");
        files.push(new File([blob],filename+"_"+String(i+1).padStart(2,"0")+".png",{type:"image/png"}));
      }
      dialog.close();await handleFiles(files);
    }catch(err){showToast(err.message)}
    finally{
      exporting=false;
      dialog.querySelectorAll("input,button").forEach(el=>el.disabled=false);
      if(dialog.open)paint();else resetDialog();
    }
  };
})();
