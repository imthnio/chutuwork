/* One worker per transfer, independent of Studio panels and their refresh cycle. */
"use strict";

const PART = 2 * 1024 ** 2;
const RETRIES = 5;
const phase = (text,retrying=false) => postMessage({phase:text,retrying});
const report = (loaded,total) => postMessage({loaded,total});

function send(url, body, progress) {
  return new Promise((resolve,reject) => {
    const xhr = new XMLHttpRequest();
    const binary = !!progress;
    xhr.open(body == null ? "GET" : "POST",url);
    xhr.responseType = binary ? "blob" : "json";
    if(body != null) xhr.setRequestHeader("Content-Type",typeof body === "string" ? "application/json" : "application/octet-stream");
    // A long download is fine. Bound the wait for a stalled connection or missing ACK.
    let timer;
    function watch() {
      clearTimeout(timer);
      timer = setTimeout(()=>xhr.abort(),45000);
    }
    xhr.onprogress = e => { watch(); if(binary) progress(xhr,e); };
    xhr.upload.onprogress = watch;
    xhr.onloadend = ()=>clearTimeout(timer);
    xhr.onerror = xhr.onabort = xhr.ontimeout = ()=>reject(new Error("连接中断或超时"));
    xhr.onload = async () => {
      if(xhr.status >= 200 && xhr.status < 300 && xhr.response) return resolve(xhr);
      let detail = xhr.response?.detail;
      if(binary) {
        try { detail = JSON.parse(await xhr.response.text()).detail; } catch {}
      }
      const error = new Error(typeof detail === "string" ? detail : "传输失败（HTTP "+xhr.status+"）");
      error.permanent = xhr.status >= 400 && xhr.status < 500 && ![408,429].includes(xhr.status);
      reject(error);
    };
    watch();
    xhr.send(body);
  });
}

async function retry(fn) {
  for(let n=0;;n++) {
    try { return await fn(); }
    catch(error) {
      if(error.permanent || n===RETRIES) throw error;
      const delay = 2**n;
      phase(error.message+"，"+delay+" 秒后自动重试（"+(n+1)+"/"+RETRIES+"）",true);
      await new Promise(resolve=>setTimeout(resolve,delay*1000));
      phase("正在重新连接，保留已确认进度…",true);
    }
  }
}

async function upload(file,meta,offset,total) {
  const token = Array.from(crypto.getRandomValues(new Uint8Array(16)),b=>b.toString(16).padStart(2,"0")).join("");
  const manifest = JSON.stringify({...meta,token,name:file.name,size:file.size});
  const base = "/api/uploads/"+token;
  try {
    let {received} = (await retry(()=>send("/api/uploads/begin",manifest))).response;
    if (!Number.isInteger(received) || received<0 || received>file.size) throw Error("无效的上传进度");
    while(received < file.size) {
      const end = Math.min(file.size,received+PART);
      const slice = file.slice(received,end);
      const ack = await retry(()=>send(base+"/part?offset="+received,slice));
      if(ack.response.received!==end) throw Error("分块回执不一致，请检查网络");
      received=end;
      report(offset+received,total);
    }
    phase("训练机已收齐，正在校验并保存…");
    const result = (await retry(()=>send(base+"/finish","{}"))).response;
    if (meta.kind==="lora" ? !result.id : ["gem_lora","h3_lora"].includes(meta.kind) ? !result.name : !Number.isInteger(result.saved)) throw Error("未收到保存回执，请检查文件列表");
    return result;
  } catch(error) {
    await fetch(base,{method:"DELETE",signal:AbortSignal.timeout(4000)}).catch(()=>{});
    throw error;
  }
}

async function uploadFiles({files,meta}) {
  const total = files.reduce((sum,file)=>sum+file.size,0);
  let offset=0,result;
  for (const [i,file] of files.entries()) {
    if(meta.kind==="image") postMessage({title:"上传图片 · "+(i+1)+" / "+files.length});
    report(offset,total);
    result = await upload(file,meta,offset,total);
    if(result.saved) postMessage({saved:1});
    offset+=file.size;
  }
  return result;
}

async function download({url,body}) {
  if(body) {
    // A transient ZIP is one snapshot, so a failed ZIP request is rebuilt in full.
    const xhr = await retry(()=>send(url,body,(_,e)=>report(e.loaded,e.lengthComputable?e.total:0)));
    if(xhr.response.type!=="application/zip") throw Error("未收到 ZIP 文件，请检查连接");
    return xhr.response;
  }
  let offset=0,total=0,version="";
  const parts=[];
  do {
    const partURL=new URL(url,location.href);
    partURL.searchParams.set("start",offset);
    partURL.searchParams.set("version",version);
    const xhr=await retry(async()=>{
      const res=await send(partURL.href,null,(x,e)=>{
        const bytes=Number(x.getResponseHeader("X-File-Size")) || (e.lengthComputable ? e.total : 0);
        if(bytes>0) report(offset+e.loaded,bytes);
      });
      const tag=res.getResponseHeader("X-File-Version");
      const size=Number(res.getResponseHeader("X-File-Size"));
      if(offset===0 && !version && !tag) {
        // Read-only endpoints such as audio outputs and preview images send a
        // whole file without the resumable-transfer headers. Accept it once.
        if(!res.response || !res.response.size) throw Error("下载内容为空");
        report(0,res.response.size);
        return res;
      }
      if(!tag || (version && tag!==version) || !size || res.getResponseHeader("X-File-Offset")!==String(offset)) {
        throw Error("文件版本或下载位置不一致");
      }
      if(res.response.size!==Math.min(4*PART,size-offset)) throw Error("分块不完整");
      total=size;
      version=tag;
      return res;
    });
    if(!version) return xhr.response;
    parts.push(xhr.response);
    offset+=xhr.response.size;
    report(offset,total);
  } while(offset<total);
  return new Blob(parts,{type:"application/octet-stream"});
}

self.onmessage = async ({data})=>{
  try {
    const result = await (data.files ? uploadFiles(data) : download(data));
    postMessage({result});
  } catch(error) {
    postMessage({error:error.message || "传输中断，请检查网络"});
  }
};
