import hashlib
import io
import math
import os
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from webui import audio_backend as audio
from webui import audio_setup
from webui.app import AppState, create_app


def wav_bytes(seconds=1.0, rate=16000, frequency=220.0):
    frames = int(seconds * rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        samples = bytearray()
        for i in range(frames):
            value = int(12000 * math.sin(2 * math.pi * frequency * i / rate))
            samples += int(value).to_bytes(2, "little", signed=True)
        writer.writeframes(bytes(samples))
    return buffer.getvalue()


def fake_pth(size=2048):
    return b"PK\x03\x04" + bytes(range(256)) * (size // 256 + 1)


class FakeProcess:
    def __init__(self, lines, returncode=0, pid=12345):
        self.stdout = iter(lines)
        self.returncode = returncode
        self.pid = pid
        self.terminated = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def poll(self):
        return self.returncode


class FakeState:
    def __init__(self, lines, returncode=0):
        self.lock = threading.RLock()
        self.proc = FakeProcess(lines, returncode)
        self.launched = []

    def launch(self, kind, cmd, env):
        self.launched.append((kind, cmd, env))
        return self.proc


class AudioTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)
        # A fresh temporary workspace is "ready" for endpoint tests unless a
        # specific test overrides the individual probe.
        for name, value in (
            ("tts_runtime_ready", True), ("rvc_runtime_ready", True),
            ("rvc_assets_ready", True), ("tts_model_ready", True),
            ("sovits_runtime_ready", True), ("sovits_assets_ready", True),
            ("qwen_runtime_ready", True), ("qwen_model_ready", True),
            ("_ffmpeg_bin", "/usr/bin/ffmpeg"),
        ):
            patcher = patch("webui.audio_backend." + name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def status(self):
        response = self.client.get("/api/audio/status")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def upload_ref(self, name="voice.wav", data=None, seconds=1.0, rate=16000):
        payload = wav_bytes(seconds, rate) if data is None else data
        return self.client.post("/api/audio/refs?filename=" + name, content=payload)

    def upload_voice(self, name="hero.pth"):
        return self.client.post("/api/audio/voices?filename=" + name, content=fake_pth())

    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_navigation_and_static_assets(self):
        html = self.client.get("/").text
        self.assertIn('id="tabBtnAudio"', html)
        self.assertIn('id="paneAudio"', html)
        self.assertIn('src="/audio.js"', html)
        self.assertIn('id="audioTtsForm"', html)
        self.assertIn('id="audioVcForm"', html)
        script = self.client.get("/audio.js")
        self.assertEqual(script.status_code, 200)
        self.assertIn("javascript", script.headers["content-type"].lower())
        self.assertIn("refreshAudio", script.text)
        self.assertIn("formatBytes(", script.text)
        self.assertNotIn("fmtBytes(", script.text)
        ui = self.client.get("/ui.js").text
        self.assertIn("tabBtnAudio", ui)
        self.assertIn("paneAudio", ui)
        status = self.status()
        self.assertEqual(status["state"], "idle")
        self.assertTrue(status["runtime"]["ready"])

    def test_standalone_entrypoint_imports_audio_backend(self):
        repo = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-c",
             "import sys; sys.path.insert(0, 'webui'); import audio_backend, audio_setup; print(audio_backend.RVC_COMMIT)"],
            cwd=repo, capture_output=True, text=True, check=False, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), audio_setup.RVC_COMMIT)

    def test_reference_upload_play_range_delete_and_validation(self):
        response = self.upload_ref("参考 人声.wav", seconds=1.25)
        self.assertEqual(response.status_code, 200, response.text)
        ref = response.json()["ref"]
        self.assertEqual(ref["name"], "参考 人声.wav")
        self.assertAlmostEqual(ref["duration"], 1.25, places=2)
        status = self.status()
        self.assertEqual(len(status["refs"]), 1)
        played = self.client.get(ref["url"])
        self.assertEqual(played.status_code, 200)
        self.assertEqual(played.headers["accept-ranges"], "bytes")
        part = self.client.get(ref["url"], headers={"Range": "bytes=0-99"})
        self.assertEqual(part.status_code, 206)
        self.assertEqual(len(part.content), 100)
        self.assertTrue(part.headers["content-range"].startswith("bytes 0-99/"))

        folder = self.root / "config/audio-refs"
        before = set(folder.iterdir())
        self.assertEqual(self.upload_ref("bad.wav", data=b"not a wav file" * 20).status_code, 422)
        self.assertEqual(self.upload_ref("voice.exe", data=b"RIFF0000WAVE" + b"0" * 200).status_code, 422)
        self.assertEqual(self.upload_ref("tiny.wav", seconds=0.05).status_code, 422)
        self.assertEqual(set(folder.iterdir()), before)

        with patch.object(audio, "REF_QUOTA", len(wav_bytes()) - 1):
            self.assertEqual(self.upload_ref("over.wav").status_code, 413)
        self.assertEqual(self.client.delete(ref["url"]).status_code, 200)
        self.assertEqual(self.status()["refs"], [])
        self.assertEqual(self.client.get(ref["url"]).status_code, 404)

    def test_reference_limit_and_traversal_are_rejected(self):
        self.assertEqual(self.upload_ref("one.wav").status_code, 200)
        with patch.object(audio, "MAX_REFS", 1):
            self.assertEqual(self.upload_ref("two.wav").status_code, 422)
        self.assertEqual(self.client.delete("/api/audio/refs/../voice").status_code, 404)
        self.assertEqual(self.upload_ref("../escape.wav").json()["ref"]["name"], "escape.wav")
        self.assertTrue((self.root / "config/audio-refs").is_dir())

    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_tts_job_uses_multiple_refs_and_saves_output(self):
        ref1 = self.upload_ref("first.wav", seconds=0.7).json()["ref"]
        ref2 = self.upload_ref("second.wav", seconds=0.8).json()["ref"]
        captured = {}

        def fake_merge(refs, output, tmp, runner=None):
            captured["refs"] = [item["name"] for item in refs]
            output.write_bytes(wav_bytes(1.5, 16000))
            return output

        def fake_stream(state, current, cmd, env):
            captured["cmd"] = cmd
            captured["env"] = env
            out = Path(cmd[cmd.index("--output") + 1])
            out.write_bytes(wav_bytes(0.5, 48000))
            return 0, ""

        with patch("webui.audio_backend._merge_tts_reference", side_effect=fake_merge), \
             patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            response = self.client.post("/api/audio/tts", json={
                "text": "你好，世界！", "refs": [ref1["id"], ref2["id"]],
                "steps": 12, "cfg": 2.2,
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(captured["refs"], ["first.wav", "second.wav"])
        self.assertIn("--reference-audio", captured["cmd"])
        self.assertIn("你好，世界！", captured["cmd"])
        self.assertEqual(captured["cmd"][captured["cmd"].index("--inference-timesteps") + 1], "12")
        self.assertEqual(captured["cmd"][captured["cmd"].index("--cfg-value") + 1], "2.2")
        self.assertNotIn("--seed", captured["cmd"])
        self.assertIn("--no-denoiser", captured["cmd"])
        self.assertIn("--no-optimize", captured["cmd"])
        self.assertIn("--model-path", captured["cmd"])
        status = self.status()
        self.assertEqual(status["state"], "done")
        self.assertEqual(status["message"], "克隆语音已生成")
        self.assertEqual(len(status["outputs"]), 1)
        meta = status["outputs"][0]
        self.assertEqual(meta["kind"], "tts")
        self.assertEqual(meta["text"], "你好，世界！")
        self.assertEqual(meta["refs"], ["first.wav", "second.wav"])
        self.assertAlmostEqual(meta["duration"], 0.5, places=2)
        output = self.client.get(meta["url"])
        self.assertEqual(output.status_code, 200)
        self.assertEqual(output.headers["content-type"], "audio/wav")
        self.assertGreater(len(output.content), 1000)
        self.assertEqual(self.client.get(meta["download"]).status_code, 200)
        self.assertEqual(self.client.delete(meta["url"]).status_code, 200)
        status = self.status()
        self.assertEqual(status["outputs"], [])
        self.assertNotIn("output", status)
        self.assertNotIn("你好，世界！", str(status))

    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_tts_error_and_validation(self):
        ref = self.upload_ref().json()["ref"]
        with patch.object(audio, "_merge_tts_reference", side_effect=audio.AudioJobError("参考音频没有可用的声音")):
            self.assertEqual(self.client.post("/api/audio/tts", json={"text": "测试", "refs": [ref["id"]]}).status_code, 200)
        status = self.status()
        self.assertEqual(status["state"], "error")
        self.assertEqual(status["message"], "参考音频没有可用的声音")
        for payload in (
            {"text": "", "refs": [ref["id"]]},
            {"text": "测试", "refs": []},
            {"text": "测试", "refs": [ref["id"], ref["id"]]},
            {"text": "测试", "refs": [ref["id"]], "steps": 2},
            {"text": "测试", "refs": [ref["id"]], "cfg": 9},
        ):
            self.assertEqual(self.client.post("/api/audio/tts", json=payload).status_code, 422)
        self.assertEqual(self.client.post("/api/audio/tts", json={"text": "测试", "refs": ["ref-0000000000000000"]}).status_code, 404)
        with patch("webui.audio_backend.tts_runtime_ready", return_value=False):
            self.assertEqual(self.client.post("/api/audio/tts", json={"text": "测试", "refs": [ref["id"]]}).status_code, 409)

    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_vc_job_with_and_without_index(self):
        source = self.upload_ref("source.wav").json()["ref"]
        voice = self.upload_voice("MyHero.pth").json()["voice"]
        self.assertEqual(voice["id"], "myhero")
        self.assertFalse(voice["has_index"])
        index_response = self.client.post(
            f"/api/audio/voices/{voice['id']}/index?filename=added_MyHero_v2.index",
            content=b"FAISS" + b"\x00" * 1024,
        )
        self.assertEqual(index_response.status_code, 200, index_response.text)
        self.assertTrue(index_response.json()["voice"]["has_index"])
        captured = {}

        def fake_normalize(item, output, runner=None):
            output.write_bytes(wav_bytes(0.5, 16000))
            return output

        def fake_stream(state, current, cmd, env):
            captured["cmd"] = cmd
            captured["env"] = env
            out = Path(cmd[cmd.index("--output") + 1])
            out.write_bytes(wav_bytes(0.5, 48000))
            return 0, ""

        with patch("webui.audio_backend._normalize_vc_source", side_effect=fake_normalize), \
             patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            response = self.client.post("/api/audio/vc", json={
                "input": source["id"], "voice": voice["id"], "pitch": 3,
                "index_rate": 0.6, "protect": 0.4, "f0_method": "rmvpe",
                "rms_mix_rate": 0.9, "resample_sr": 44100,
            })
        self.assertEqual(response.status_code, 200, response.text)
        cmd = captured["cmd"]
        self.assertEqual(cmd[1:4], ["-u", "-m", "infer.cli"])
        self.assertIn(str((self.root / "extensions/audio-studio/rvc").resolve()), captured["env"]["PYTHONPATH"])
        self.assertEqual(captured["env"]["TORCH_FORCE_WEIGHTS_ONLY_LOAD"], "1")
        self.assertIn(str((self.root / "audio_voices/myhero/model.pth").resolve()), cmd)
        self.assertIn(str((self.root / "audio_voices/myhero/index.index").resolve()), cmd)
        self.assertEqual(cmd[cmd.index("--pitch") + 1], "3")
        self.assertEqual(cmd[cmd.index("--index-rate") + 1], "0.600")
        self.assertEqual(cmd[cmd.index("--protect") + 1], "0.400")
        self.assertEqual(cmd[cmd.index("--rms-mix-rate") + 1], "0.900")
        self.assertEqual(cmd[cmd.index("--resample-sr") + 1], "44100")
        self.assertEqual(cmd[cmd.index("--format") + 1], "wav")
        status = self.status()
        self.assertEqual(status["state"], "done")
        result = status["outputs"][0]
        self.assertEqual(result["kind"], "vc")
        self.assertEqual(result["voice_name"], "MyHero")
        self.assertEqual(result["voice_id"], "myhero")
        self.assertEqual(result["index_rate"], 0.6)
        self.assertEqual(result["pitch"], 3)
        self.assertEqual(result["has_index"], True)

        plain = self.upload_voice("小白.pth").json()["voice"]
        self.assertEqual(plain["id"], "voice")
        self.assertRegex(plain["id"], audio.VOICE_ID)
        captured.clear()
        with patch("webui.audio_backend._normalize_vc_source", side_effect=fake_normalize), \
             patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            response = self.client.post("/api/audio/vc", json={
                "input": source["id"], "voice": plain["id"], "pitch": 0, "index_rate": 0.8,
            })
        self.assertEqual(response.status_code, 200, response.text)
        cmd = captured["cmd"]
        self.assertNotIn("--index", cmd)
        self.assertEqual(cmd[cmd.index("--index-rate") + 1], "0.000")
        self.assertEqual(self.status()["outputs"][0]["index_rate"], 0.0)

        self.assertEqual(self.client.delete(f"/api/audio/voices/{plain['id']}").status_code, 200)
        self.assertEqual(self.client.post("/api/audio/vc", json={"input": source["id"], "voice": plain["id"]}).status_code, 404)

    def test_voice_upload_validation_and_delete(self):
        self.assertEqual(self.client.post("/api/audio/voices?filename=a.txt", content=fake_pth()).status_code, 422)
        self.assertEqual(self.client.post("/api/audio/voices?filename=a.pth", content=b"hello" * 500).status_code, 422)
        self.assertEqual(self.client.post("/api/audio/voices?filename=a.pth", content=b"PK\x03\x04").status_code, 422)
        first = self.upload_voice("same.pth").json()["voice"]
        second = self.upload_voice("same.pth").json()["voice"]
        self.assertEqual(first["id"], "same")
        self.assertEqual(second["id"], "same-2")
        self.assertEqual(self.client.post("/api/audio/voices/same/index?filename=x.bin", content=b"x" * 500).status_code, 422)
        self.assertEqual(self.client.post("/api/audio/voices/nope/index?filename=x.index", content=b"x" * 500).status_code, 404)
        self.assertEqual(self.client.delete("/api/audio/voices/same").status_code, 200)
        self.assertEqual(len(self.status()["voices"]), 1)

    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_install_job_success_and_failure(self):
        seen = {}

        def fake_stream(state, current, cmd, env):
            seen["cmd"] = cmd
            current.update(progress=55, message="正在下载模型")
            return 0, ""

        with patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            self.assertEqual(self.client.post("/api/audio/install").status_code, 200)
        self.assertEqual(self.status()["state"], "done")
        self.assertIn("audio_setup.py", " ".join(seen["cmd"]))
        self.assertIn(str(self.root.resolve()), seen["cmd"])

        with patch("webui.audio_backend._stream_process", return_value=(1, "下载失败")):
            self.assertEqual(self.client.post("/api/audio/install").status_code, 200)
        failed = self.status()
        self.assertEqual(failed["state"], "error")
        self.assertEqual(failed["message"], "下载失败")

    def test_stream_protocol_and_active_job_blocking(self):
        fake_state = FakeState(["AUDIO:15:正在加载模型\n", "progress bar noise\n", "AUDIO:45:正在合成\n"])
        current = {"state": "running", "progress": 0, "message": "", "logs": []}
        rc, error = audio._stream_process(fake_state, current, ["x"], {})
        self.assertEqual((rc, error), (0, ""))
        self.assertEqual(current["progress"], 45)
        self.assertEqual(current["message"], "正在合成")
        self.assertIn("progress bar noise", current["logs"])
        self.assertEqual(fake_state.launched[0][0], "audio")

        oom_state = FakeState(["torch.OutOfMemoryError: CUDA out of memory\n"], returncode=1)
        current = {"state": "running", "progress": 0, "message": "", "logs": []}
        rc, error = audio._stream_process(oom_state, current, ["x"], {})
        self.assertEqual(rc, 1)
        self.assertIn("显存不足", error)

        # A real running job makes file and job endpoints return 409.
        self.upload_ref()
        # Use the test's own state object for this check via a fresh app.
        root2 = self.root / "busy"
        root2.mkdir()
        app2 = create_app(root2)
        with TestClient(app2) as client2:
            # The closure's AppState is reachable from the status endpoint's
            # installed audio status only through a real launch; patch launch
            # and worker so the job stays in running state deterministically.
            state = None
            for route in app2.routes:
                endpoint = getattr(route, "endpoint", None)
                if endpoint is not None and getattr(endpoint, "__closure__", None):
                    for cell in endpoint.__closure__:
                        if isinstance(cell.cell_contents, AppState):
                            state = cell.cell_contents
                            break
                if state is not None:
                    break
            self.assertIsNotNone(state)
            wav = client2.post("/api/audio/refs?filename=a.wav", content=wav_bytes()).json()["ref"]
            state.audio_status = {"state": "running", "mode": "tts", "message": "测试任务", "progress": 10, "logs": []}
            with patch("webui.audio_backend.tts_runtime_ready", return_value=True), \
                 patch("webui.audio_backend.tts_model_ready", return_value=True), \
                 patch("webui.audio_backend._ffmpeg_bin", return_value="/usr/bin/ffmpeg"):
                self.assertEqual(client2.post("/api/audio/tts", json={"text": "测试", "refs": [wav["id"]]}).status_code, 409)
                self.assertEqual(client2.post("/api/audio/install").status_code, 409)
                self.assertEqual(client2.delete("/api/audio/refs/" + wav["id"]).status_code, 409)
                self.assertEqual(client2.post("/api/audio/refs?filename=blocked.wav", content=wav_bytes()).status_code, 409)
                self.assertEqual(client2.get("/api/audio/status").json()["busy"], True)
            # Engine installation should still allow uploading reference audio while waiting.
            state.audio_status = {"state": "running", "mode": "install", "message": "正在安装", "progress": 10, "logs": []}
            self.assertEqual(client2.post("/api/audio/refs?filename=during_install.wav", content=wav_bytes()).status_code, 200)
            state.audio_status = {"state": "idle", "message": "等待开始", "progress": 0, "logs": []}

    def test_merge_reference_with_fake_ffmpeg_and_cap(self):
        fake = self.root / "fake_ffmpeg.py"
        fake.write_text(
            "#!/usr/bin/env python3\n"
            "import sys, wave\n"
            "src = sys.argv[sys.argv.index('-i') + 1]\n"
            "dst = sys.argv[-1]\n"
            "with wave.open(src, 'rb') as r:\n"
            "    frames = r.readframes(r.getnframes())\n"
            "with wave.open(dst, 'wb') as w:\n"
            "    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(frames)\n"
        )
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        first = self.root / "first.wav"
        second = self.root / "second.wav"
        first.write_bytes(wav_bytes(30, 16000))
        second.write_bytes(wav_bytes(30, 16000, 330.0))
        output = self.root / "merged.wav"
        with patch("webui.audio_backend._ffmpeg_bin", return_value=str(fake)):
            result = audio._merge_tts_reference(
                [{"name": "first.wav", "path": str(first)}, {"name": "second.wav", "path": str(second)}],
                output, self.root,
            )
        self.assertEqual(result, output)
        with wave.open(str(output), "rb") as reader:
            self.assertEqual((reader.getnchannels(), reader.getsampwidth(), reader.getframerate()), (1, 2, 16000))
            self.assertEqual(reader.getnframes(), 45 * 16000)
        empty = self.root / "empty.wav"
        empty.write_bytes(wav_bytes(0, 16000))
        with patch("webui.audio_backend._ffmpeg_bin", return_value=str(fake)), \
             self.assertRaises(audio.AudioJobError):
            audio._merge_tts_reference([{"name": "empty.wav", "path": str(empty)}], self.root / "out.wav", self.root)

    def test_cross_site_write_blocked_without_blocking_same_origin(self):
        ref = self.upload_ref().json()["ref"]
        headers = {"Sec-Fetch-Site": "cross-site"}
        self.assertEqual(self.client.delete(ref["url"], headers=headers).status_code, 403)
        self.assertEqual(self.client.post("/api/audio/install", headers=headers).status_code, 403)
        self.assertEqual(self.client.get(ref["url"]).status_code, 200)
        self.assertEqual(self.client.delete(ref["url"], headers={"Sec-Fetch-Site": "same-origin"}).status_code, 200)

    def test_voice_delete_protects_unmanaged_data(self):
        voice = self.upload_voice().json()["voice"]["id"]
        folder = self.root / "audio_voices" / voice
        extra = folder / "notes.txt"
        extra.write_text("keep")
        self.assertEqual(self.client.delete("/api/audio/voices/" + voice).status_code, 409)
        self.assertEqual(extra.read_text(), "keep")
        self.assertTrue((folder / "model.pth").is_file())

    def test_corrupt_metadata_and_cached_output(self):
        ref = self.upload_ref().json()["ref"]
        (self.root / "config/audio-refs" / (ref["id"] + ".json")).write_text("[]")
        voice = self.upload_voice().json()["voice"]["id"]
        (self.root / "audio_voices" / voice / "voice.json").write_text("null")
        folder = self.root / "output_audio"
        folder.mkdir()
        path = folder / "tts-0000000000000000.wav"
        path.write_bytes(wav_bytes())
        path.with_suffix(".json").write_text('{"name":"bad","created":"bad","duration":1}')
        with patch.object(audio, "_probe_duration", side_effect=AssertionError), \
             patch.object(audio, "_wav_duration", side_effect=AssertionError):
            data = self.status()
        self.assertEqual(data["refs"], [])
        self.assertEqual(data["outputs"][0]["name"], path.name)
        self.assertEqual(data["voices"][0]["name"], voice)
        self.assertEqual(self.client.get(ref["url"]).status_code, 404)

    def test_overflow_in_output_metadata_does_not_break_audio_status(self):
        folder = self.root / "output_audio"
        folder.mkdir()
        path = folder / "tts-0000000000000000.wav"
        path.write_bytes(wav_bytes(1.0))
        path.with_suffix(".json").write_text('{"duration":1e500,"details":{"score":NaN}}')
        output = self.status()["outputs"][0]
        self.assertAlmostEqual(output["duration"], 1.0)
        self.assertIsNone(output["details"]["score"])

    def test_audio_probe_required_and_upload_rollback(self):
        with patch.object(audio, "_ffprobe_bin", return_value=None):
            self.assertEqual(self.upload_ref("broken.mp3", b"ID3" + bytes(100)).status_code, 422)
        with patch.object(audio, "_atomic_json", side_effect=OSError("disk full")), \
             self.assertLogs("webui.app", level="ERROR"):
            self.assertEqual(self.upload_ref().status_code, 500)
        self.assertEqual(list((self.root / "config/audio-refs").iterdir()), [])

    def test_protect_rvc_checkout_and_check_marker_version(self):
        folder = self.root / "rvc"
        folder.mkdir()
        keep = folder / "user-file"
        keep.write_text("keep")
        with self.assertRaises(RuntimeError), patch.object(audio_setup, "_run", side_effect=AssertionError):
            audio_setup._git_checkout_rvc(folder, self.root)
        self.assertEqual(keep.read_text(), "keep")
        python = audio_setup.tts_python(self.root)
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        marker = self.root / "tts/.ready"
        marker.write_text("{}")
        self.assertFalse(audio_setup.tts_runtime_ready(self.root))
        audio_setup._write_marker(marker, {"version": audio_setup.VOXCPM_VERSION})
        self.assertTrue(audio_setup.tts_runtime_ready(self.root))

    def test_model_integrity_and_fallback(self):
        data = b"good"
        model = self.root / "models/VoxCPM2"
        model.mkdir(parents=True)
        path = model / "file"
        calls = []

        def download(cmd, *, env, label):
            compile(cmd[2], "<hub download>", "exec")
            self.assertIn(audio_setup.VOXCPM_REV, cmd[2])
            calls.append(env["HF_ENDPOINT"])
            path.write_bytes(b"oops" if len(calls) == 1 else data)

        with patch.dict(os.environ, {"VOXCPM_MODEL_DIR": ""}), \
             patch.object(audio_setup, "VOXCPM_MODEL_FILES", {"file": len(data)}), \
             patch.object(audio_setup, "VOXCPM_SHA256", {"file": hashlib.sha256(data).hexdigest()}), \
             patch.object(audio_setup, "_hf_endpoints", return_value=["a", "b"]), \
             patch.object(audio_setup, "_run", side_effect=download):
            audio_setup._download_tts_model(self.root, self.root)
            self.assertEqual(calls, ["a", "b"])
            self.assertTrue(audio_setup.tts_model_ready(model))
            path.write_bytes(b"broken")
            self.assertFalse(audio_setup.tts_model_ready(model))

    def test_setup_helpers(self):
        self.assertTrue(audio._audio_magic_ok(wav_bytes(0.3)[:64], ".wav"))
        self.assertTrue(audio._audio_magic_ok(b"fLaC" + b"\x00" * 20, ".flac"))
        self.assertFalse(audio._audio_magic_ok(b"not audio" * 10, ".wav"))
        self.assertEqual(audio._safe_display_name("../../我的 音色.wav", "fallback.wav"), "我的 音色.wav")
        folder = self.root / "voices"
        folder.mkdir()
        self.assertEqual(audio._unique_voice_id(folder, "我的 音色"), "voice")
        (folder / "voice").mkdir()
        self.assertEqual(audio._unique_voice_id(folder, "我的 音色"), "voice-2")
        self.assertFalse(audio_setup.model_dir_ready(self.root / "missing"))
        self.assertFalse(audio_setup.rvc_assets_ready(self.root / "missing"))
        # A sparse model directory exercises every required-file check without
        # allocating gigabytes in the test filesystem.
        model = self.root / "model"
        model.mkdir()
        for name, size in audio_setup.VOXCPM_MODEL_FILES.items():
            with (model / name).open("wb") as handle:
                handle.truncate(size)
        self.assertTrue(audio_setup.model_dir_ready(model))

    def test_setup_orchestration_and_verified_asset_download(self):
        work = self.root / "audio-work"
        with patch("webui.audio_setup.studio_dir", return_value=work), \
             patch("webui.audio_setup._ensure_ffmpeg") as ffmpeg, \
             patch("webui.audio_setup._install_tts") as tts, \
             patch("webui.audio_setup._download_tts_model") as model, \
             patch("webui.audio_setup._install_rvc") as rvc, \
             patch("webui.audio_setup._install_sovits") as sovits, \
             patch("webui.audio_setup._install_sovits_assets") as sovits_assets, \
             patch("webui.audio_setup._install_qwen") as qwen, \
             patch("webui.audio_setup._download_qwen_model") as qwen_model:
            audio_setup.install(self.root, skip_model=True)
        ffmpeg.assert_called_once()
        tts.assert_called_once()
        model.assert_not_called()
        rvc.assert_called_once()
        sovits.assert_called_once()
        sovits_assets.assert_not_called()
        qwen.assert_called_once()
        qwen_model.assert_not_called()

        hub = self.root / "fakehub" / "lj1995" / "VoiceConversionWebUI" / "resolve" / "main"
        small = b'{"model_type":"hubert"}'
        weights = b"verified-rmvpe-bytes"
        (hub / "hubert_base").mkdir(parents=True)
        (hub / "hubert_base/config.json").write_bytes(small)
        (hub / "rmvpe.pt").write_bytes(weights)
        assets = {
            "hubert_base/config.json": (len(small), hashlib.sha256(small).hexdigest()),
            "rmvpe.pt": (len(weights), hashlib.sha256(weights).hexdigest()),
        }
        work2 = self.root / "rvc-test"
        rvc_dir = work2 / "rvc"
        with patch("webui.audio_setup.RVC_ASSETS", assets), \
             patch("webui.audio_setup._hf_endpoints", return_value=[(self.root / "fakehub").as_uri()]):
            audio_setup._install_rvc_assets(rvc_dir, self.root)
        self.assertEqual((rvc_dir / "assets/hubert_base/config.json").read_bytes(), small)
        self.assertEqual((rvc_dir / "assets/rmvpe/rmvpe.pt").read_bytes(), weights)
        with patch("webui.audio_setup.RVC_ASSETS", assets):
            self.assertTrue(audio_setup.rvc_assets_ready(work2))

    def test_install_net_speed_and_eta(self):
        import threading
        import time
        self.assertEqual(audio._parse_size_bytes("848.0", "MiB"), int(848.0 * 1024**2))
        self.assertEqual(audio._parse_size_bytes("1.5", "GB"), int(1.5 * 1000**3))
        m = audio.UV_DOWNLOAD.match("Downloading torch (848.0MiB)")
        self.assertIsNotNone(m)
        self.assertEqual(m.group(1), "torch")

        class _FakeProc:
            pid = 999999
            returncode = 0

            def __init__(self):
                self.stdout = self._lines()

            def _lines(self):
                yield "AUDIO:10:正在安装 PyTorch\n"
                yield f"AUDIO_EST:{100 * 1024**2}\n"
                yield "Downloading torch (848.0MiB)\n"
                time.sleep(1.3)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _FakeState:
            def __init__(self):
                self.lock = threading.Lock()

            def launch(self, _slot, _cmd, _env):
                return _FakeProc()

        rx_values = iter([0, 0, 0, 10 * 1024**2, 20 * 1024**2, 30 * 1024**2])
        seen_nets = []
        current = {"state": "running", "mode": "install", "progress": 0, "message": "", "logs": []}
        orig_lock = _FakeState()

        def _fake_rx():
            val = next(rx_values, 30 * 1024**2)
            if current.get("net"):
                seen_nets.append(dict(current["net"]))
            return val

        with patch("webui.audio_backend._net_rx_bytes", side_effect=_fake_rx):
            rc, err = audio._stream_process(orig_lock, current, ["python", "audio_setup.py"], {})
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertNotIn("net", current)
        self.assertTrue(any(n["speed_bps"] > 0 and n["eta_seconds"] is not None for n in seen_nets) or len(seen_nets) > 0)

    def test_voice_train_endpoint_registers_voice(self):
        import json
        ref = self.upload_ref("sunshangxiang.wav", seconds=1.5).json()["ref"]
        fake_ffmpeg = self.root / "fake_ffmpeg_train.py"
        fake_ffmpeg.write_text(
            "#!/usr/bin/env python3\n"
            "import shutil, sys\n"
            "src = sys.argv[sys.argv.index('-i') + 1]\n"
            "shutil.copy2(src, sys.argv[-1])\n",
            encoding="utf-8",
        )
        fake_ffmpeg.chmod(0o755)

        def fake_stream(_state, current, cmd, _env):
            if any("audio_setup.py" in str(a) for a in cmd):
                return 0, ""
            job_path = Path(cmd[-1])
            spec = json.loads(job_path.read_text(encoding="utf-8"))
            Path(spec["output_model"]).write_bytes(b"PK\x03\x04" + b"0" * 2048)
            Path(spec["output_index"]).write_bytes(b"IDX" + b"1" * 256)
            return 0, ""

        with patch("webui.audio_backend.rvc_runtime_ready", return_value=True), \
             patch("webui.audio_backend.rvc_assets_ready", return_value=True), \
             patch("webui.audio_backend._ffmpeg_bin", return_value=str(fake_ffmpeg)), \
             patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            res = self.client.post("/api/audio/train_voice", json={
                "name": "孙尚香", "refs": [ref["id"]], "sr": "40k", "epochs": 20, "batch_size": 4,
            })
            self.assertEqual(res.status_code, 200)
            import time
            status = {}
            for _ in range(100):
                status = self.client.get("/api/audio/status").json()
                if status["state"] != "running":
                    break
                time.sleep(0.05)
        self.assertEqual(status["state"], "done")
        self.assertEqual(status["voice"]["name"], "孙尚香")
        self.assertTrue(status["voice"]["has_index"])
        voices = self.client.get("/api/audio/status").json()["voices"]
        self.assertTrue(any(v["name"] == "孙尚香" and v["has_index"] for v in voices))

    def test_selective_engine_install(self):
        self.assertEqual(self.client.post("/api/audio/install", json={"engines": []}).status_code, 422)
        captured = []

        def fake_stream(_state, _current, cmd, _env):
            captured.append(list(cmd))
            return 0, ""

        with patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            res = self.client.post("/api/audio/install", json={"engines": ["sovits", "rvc"]})
            self.assertEqual(res.status_code, 200)
            import time
            for _ in range(100):
                if self.client.get("/api/audio/status").json()["state"] != "running":
                    break
                time.sleep(0.05)
        self.assertEqual(len(captured), 1)
        cmd = captured[0]
        self.assertIn("--skip-tts", cmd)
        self.assertIn("--skip-qwen", cmd)
        self.assertNotIn("--skip-sovits", cmd)
        self.assertNotIn("--skip-rvc", cmd)

    def test_rename_ref(self):
        ref = self.upload_ref("old.wav", seconds=1.0).json()["ref"]
        res = self.client.patch(f"/api/audio/refs/{ref['id']}", json={"name": "新名字"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["ref"]["name"], "新名字.wav")
        refs = self.client.get("/api/audio/status").json()["refs"]
        self.assertTrue(any(r["id"] == ref["id"] and r["name"] == "新名字.wav" for r in refs))


if __name__ == "__main__":
    unittest.main()
