"""启动前仅检查本训练台需要的端口。已在工作的训练进程和其他应用保持原样。"""

import os
import socket
import sys
from pathlib import Path

import psutil


def select_ports(root: Path, ports: tuple[int, ...], fallback: bool) -> tuple[int, ...]:
    scripts = ("krea2_easy_ui/app.py", "gui.py", "train_monitor/server.py", "krea2_easy_ui/app.py")
    if len(ports) not in (3, 4) or len(set(ports)) != len(ports) or not all(1 <= p <= 65535 for p in ports):
        raise SystemExit("请设置不同的端口号，范围 1 到 65535")
    owned = set()
    for conn in psutil.net_connections(kind="tcp"):
        if conn.status != psutil.CONN_LISTEN or conn.laddr.port not in ports:
            continue
        script = root / scripts[ports.index(conn.laddr.port)]
        try:
            if conn.pid is not None:
                proc = psutil.Process(conn.pid)
                args = proc.cmdline()
                if len(args) > 1 and Path(args[1]) == script and Path(proc.cwd()) == root:
                    owned.add(proc)
                    continue
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            pass
        if len(ports) == 4 and conn.laddr.port == ports[3]:
            print(f"本机兼容端口 {ports[3]} 已占用，跳过该入口。", file=sys.stderr)
            return select_ports(root, ports[:3], False)
        if fallback:
            print(f"端口 {conn.laddr.port} 被其他服务占用，改用 16006 / 16007 / 16008", file=sys.stderr)
            return select_ports(root, (16006, 16007, 16008), False)
        raise SystemExit(f"端口 {conn.laddr.port} 已占用，请换端口启动，原服务保持运行。")
    for proc in owned:
        if any(child not in owned for child in proc.children()):
            raise SystemExit("训练台还有后台任务，请等任务结束再重启")
    for proc in owned:
        try:
            proc.terminate()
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
    if not all(x.isdecimal() for x in raw):
        raise SystemExit("端口必须是整数")
    print(*select_ports(Path.cwd(), tuple(map(int, raw)), os.environ.get("KREA2_FALLBACK") == "1"))
