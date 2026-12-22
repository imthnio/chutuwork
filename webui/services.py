"""启动前仅检查本训练台需要的端口。已在工作的训练进程和其他应用保持原样。"""

import os
import socket
import sys
from http.client import HTTPConnection, HTTPException
from pathlib import Path

import psutil

SCRIPTS = ("krea2_easy_ui/app.py", "gui.py", "train_monitor/server.py", "krea2_easy_ui/app.py")


def ensure_idle(proc, args, owned=()):
    if any(child not in owned for child in proc.children()):
        raise SystemExit("训练台还有后台任务，请等任务结束后再次运行安装或启动命令")
    # 分块上传和任务准备阶段没有独立子进程。旧版没有此接口，仍检查子进程。
    if len(args) < 2 or not args[1].endswith("/krea2_easy_ui/app.py") or "--port" not in args:
        return
    host = args[args.index("--host") + 1] if "--host" in args else "127.0.0.1"
    if host == "0.0.0.0":
        host = "127.0.0.1"
    conn = HTTPConnection(host, int(args[args.index("--port") + 1]), timeout=5)
    try:
        conn.request("GET", "/api/update-status")
        with conn.getresponse() as response:
            if response.status == 409:
                raise SystemExit("训练台仍有任务或上传，请等结束后再次运行命令")
            if response.status not in (204, 404):
                raise SystemExit("无法确认训练台空闲，已保留原服务，请稍后重试")
    except (OSError, HTTPException) as exc:
        raise SystemExit("训练台暂时没有响应，已保留原服务，请稍后重试") from exc
    finally:
        conn.close()


def check_idle(root):
    scripts = {str(root / name) for name in SCRIPTS}
    for proc in psutil.process_iter(["cmdline"]):
        args = proc.info["cmdline"] or []
        if len(args) < 2 or args[1] not in scripts:
            continue
        try:
            if Path(proc.cwd()) == root:
                ensure_idle(proc, args)
        except psutil.AccessDenied as exc:
            raise SystemExit("权限不足，无法确认训练台空闲，已保留原服务") from exc
        except psutil.NoSuchProcess:
            continue


def select_ports(root: Path, ports: tuple[int, ...], fallback: bool) -> tuple[int, ...]:
    if len(ports) not in (3, 4) or len(set(ports)) != len(ports) or not all(1 <= p <= 65535 for p in ports):
        raise SystemExit("请设置不同的端口号，范围 1 到 65535")
    owned = set()
    for conn in psutil.net_connections(kind="tcp"):
        port = getattr(conn.laddr, "port", None)
        if conn.status != psutil.CONN_LISTEN or not isinstance(port, int) or port not in ports:
            continue
        script = root / SCRIPTS[ports.index(port)]
        try:
            if conn.pid is not None:
                proc = psutil.Process(conn.pid)
                args = proc.cmdline()
                if len(args) > 1 and Path(args[1]) == script and Path(proc.cwd()) == root:
                    owned.add(proc)
                    continue
        except psutil.AccessDenied as exc:
            # An unidentified listener is a conflict, never a service we can stop.
            if not fallback and not (len(ports) == 4 and port == ports[3]):
                raise SystemExit(f"权限不足，无法确认端口 {port} 的归属，已保留原服务") from exc
        except psutil.NoSuchProcess:
            continue
        if len(ports) == 4 and port == ports[3]:
            print(f"本机兼容端口 {ports[3]} 已占用，跳过该入口。", file=sys.stderr)
            return select_ports(root, ports[:3], False)
        if fallback:
            print(f"端口 {port} 被其他服务占用，改用 16006 / 16007 / 16008", file=sys.stderr)
            return select_ports(root, (16006, 16007, 16008), False)
        raise SystemExit(f"端口 {port} 已占用，请换端口启动，原服务保持运行。")
    for proc in owned:
        try:
            ensure_idle(proc, proc.cmdline(), owned)
        except psutil.AccessDenied as exc:
            raise SystemExit("权限不足，无法确认训练台空闲，已保留原服务") from exc
        except psutil.NoSuchProcess:
            continue
    for proc in owned:
        try:
            proc.terminate()
        except psutil.AccessDenied as exc:
            raise SystemExit("权限不足，无法停止旧训练台") from exc
        except psutil.NoSuchProcess:
            continue
    _, alive = psutil.wait_procs(list(owned), timeout=12)
    if alive:
        raise SystemExit("旧训练台未正常退出，请稍后再试")
    for port in ports:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("0.0.0.0", port))
            except OSError as exc:
                raise SystemExit(f"端口 {port} 无法使用：{exc}") from exc
    return ports


if __name__ == "__main__":
    raw = sys.argv[1:]
    if len(raw) == 2 and raw[0] == "--check-idle":
        check_idle(Path(raw[1]).resolve())
        sys.exit(0)
    if not all(x.isdecimal() for x in raw):
        raise SystemExit("端口必须是整数")
    print(*select_ports(Path.cwd(), tuple(map(int, raw)), os.environ.get("KREA2_FALLBACK") == "1"))
