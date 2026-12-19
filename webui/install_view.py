"""Temporary, read-only setup progress on the local AutoDL application port."""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>出图工作台</title>
<style>
body{margin:0;color:#242334;font:16px/1.6 system-ui;background:#f6f6fa}
header{background:white;padding:18px 5%;font-weight:750;border-bottom:1px solid #e6e5ec}
main{width:min(650px,86%);margin:14vh auto}
section{padding:6%;border-radius:20px;background:white;border:1px solid #e3e3ed}
progress{width:100%;height:13px;accent-color:#6954ef}
h1{font-size:24px;margin-top:0}p{font-size:14px;color:#68687c}
#stats{font-variant-numeric:tabular-nums;color:#5141bd}
</style><header>出图工作台</header><main><section>
<h1 id="phase">正在准备安装环境</h1>
<progress id="meter" aria-label="当前文件下载进度" max="100"></progress>
<p id="stats"></p><p>剩余时间只计算当前文件。安装期间暂不能上传。工作台会在准备好后自动打开，届时即可选择文件上传。</p>
</section></main>
<script>
async function poll(){
 try{
  const res=await fetch('/api/install-progress',{cache:'no-store',signal:AbortSignal.timeout(10000)});
  if(res.status===404){location.reload();return}
  if(!res.ok)throw Error();
  const s=await res.json();
  document.getElementById('phase').textContent=s.phase;
  const bar=document.getElementById('meter');
  if(s.percent!=null)bar.value=s.percent;else bar.removeAttribute('value');
  document.getElementById('stats').textContent=s.detail;
 }catch(e){document.getElementById('stats').textContent='正在等待服务启动…'}
  setTimeout(poll,2000);
}
poll();
</script>""".encode()


def report(directory):
    directory = Path(directory)
    stage = directory / "phase"
    try:
        stage_mtime = stage.stat().st_mtime_ns
        phase = stage.read_text().strip() or "正在准备安装环境"
    except OSError:
        return {"phase": "正在准备安装环境", "detail": "正在准备…"}
    result = {"phase": phase, "detail": "正在准备…"}
    for file in ("file", "network"):
        try:
            path = directory / file
            if path.stat().st_mtime_ns < stage_mtime:
                continue
            if time.time() - path.stat().st_mtime > 12:
                continue
            text = path.read_text().strip()
            if file == "file":
                data = json.loads(text)
                if isinstance(data, dict):
                    return data
                continue
            if text:
                result["detail"] = text
        except (OSError, ValueError):
            continue
    return result


class Server(ThreadingHTTPServer):
    directory: Path


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/":
            data, kind = PAGE, "text/html"
        elif path == "/api/install-progress":
            directory = getattr(self.server, "directory", Path("."))
            data, kind = (
                json.dumps(report(directory)).encode(),
                "application/json",
            )
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    try:
        with Server(("127.0.0.1", int(sys.argv[1])), Handler) as server:
            server.timeout = 1
            server.directory = Path(sys.argv[2])
            while os.getppid() == int(sys.argv[3]):
                server.handle_request()
    except OSError:
        print("[安装] 临时进度页不可用，继续在终端显示进度。", flush=True)
