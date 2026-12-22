"""训练台入口、端口冲突和任务保护测试，不需要 GPU。"""

import json
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.request import ProxyHandler, build_opener

import psutil

from webui.services import check_idle, select_ports


def listener(port, pid):
    return SimpleNamespace(status=psutil.CONN_LISTEN, laddr=SimpleNamespace(port=port), pid=pid)


class AutoDLTests(unittest.TestCase):
    ports = (6008, 16007, 16008, 16006)

    @patch("webui.services.psutil.Process")
    @patch("webui.services.psutil.net_connections")
    def test_busy_platform_port_preserves_other_services(self, connections, process):
        connections.return_value = [listener(6008, 5)]
        process.return_value.cmdline.return_value = ["python", "/elsewhere/app.py"]
        with self.assertRaisesRegex(SystemExit, "6008 已占用"):
            select_ports(Path("/trainer"), self.ports, False)
        process.return_value.terminate.assert_not_called()

    @patch("webui.services.socket.socket")
    @patch("webui.services.psutil.net_connections")
    def test_optional_ssh_port_can_be_skipped(self, connections, _socket):
        connections.return_value = [listener(16006, None), listener(6006, None)]
        self.assertEqual(select_ports(Path("/trainer"), self.ports, False), self.ports[:3])

    @patch("webui.services.psutil.Process")
    @patch("webui.services.psutil.net_connections")
    def test_shared_process_with_active_training(self, connections, process):
        connections.return_value = [listener(6008, 5), listener(16006, 5)]
        ui = process.return_value
        ui.cmdline.return_value = ["python", "/trainer/krea2_easy_ui/app.py"]
        ui.cwd.return_value = "/trainer"
        ui.children.return_value = [MagicMock()]
        with self.assertRaisesRegex(SystemExit, "后台任务"):
            select_ports(Path("/trainer"), self.ports, False)
        ui.terminate.assert_not_called()

    @patch("webui.services.HTTPConnection")
    @patch("webui.services.psutil.Process")
    @patch("webui.services.psutil.net_connections")
    def test_upload_blocks_restart_without_child(self, connections, process, http):
        connections.return_value = [listener(6008, 5)]
        ui = process.return_value
        ui.cmdline.return_value = ["python", "/trainer/krea2_easy_ui/app.py", "--port", "6008"]
        ui.cwd.return_value = "/trainer"
        ui.children.return_value = []
        http.return_value.getresponse.return_value.__enter__.return_value.status = 409
        with self.assertRaisesRegex(SystemExit, "上传"):
            select_ports(Path("/trainer"), self.ports, False)
        ui.terminate.assert_not_called()
        http.return_value.close.assert_called_once()

    @patch("webui.services.psutil.wait_procs", return_value=([], []))
    @patch("webui.services.socket.socket")
    @patch("webui.services.psutil.Process")
    @patch("webui.services.psutil.net_connections")
    def test_inspection_denied_never_terminates_service(self, connections, process, _socket, _wait):
        connections.return_value = [listener(6008, 5)]
        ui = process.return_value
        ui.info = {"cmdline": ["python", "/trainer/krea2_easy_ui/app.py"]}
        ui.cmdline.return_value = ui.info["cmdline"]
        ui.cwd.return_value = "/trainer"
        ui.children.side_effect = psutil.AccessDenied(5)
        with (
            patch("webui.services.psutil.process_iter", return_value=[ui]),
            self.assertRaisesRegex(SystemExit, "权限不足"),
        ):
            check_idle(Path("/trainer"))
        with self.assertRaisesRegex(SystemExit, "权限不足"):
            select_ports(Path("/trainer"), self.ports, False)
        ui.terminate.assert_not_called()

    def test_real_webui_on_two_ports(self):
        with ExitStack() as stack:
            ports = [stack.enter_context(socket.create_server(("127.0.0.1", 0))).getsockname()[1] for _ in range(2)]
        opener = build_opener(ProxyHandler({}))
        with tempfile.TemporaryDirectory() as root:
            app = Path(__file__).resolve().parents[1] / "webui/app.py"
            args = [sys.executable, str(app), "--host", "127.0.0.1", "--port", str(ports[0]),
                    "--alias-port", str(ports[1]), "--repo-root", root]
            with subprocess.Popen(args) as proc:
                try:
                    for port in ports:
                        for _ in range(100):
                            self.assertIsNone(proc.poll())
                            try:
                                with opener.open(f"http://127.0.0.1:{port}/api/status", timeout=2) as response:
                                    self.assertIn("ui_version", json.load(response))
                                break
                            except OSError:
                                time.sleep(0.1)
                        else:
                            self.fail(f"训练台端口 {port} 未就绪")
                finally:
                    proc.terminate()
                    proc.wait(timeout=10)
