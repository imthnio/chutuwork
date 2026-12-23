"""Integration tests for the GPT-SoVITS and Qwen3-TTS engines in 语音工坊."""

import contextlib
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import tempfile
import types
import unittest
import wave
import zipfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from webui import audio_backend as audio
from webui import audio_setup, qwen_worker, sovits_worker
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
class EngineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)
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

    def upload_ref(self, name="voice.wav", seconds=1.0):
        return self.client.post("/api/audio/refs?filename=" + name, content=wav_bytes(seconds)).json()["ref"]

    def fake_normalize(self, captured):
        def run(item, output, rate=32000, runner=None):
            captured["normalized"] = {"name": item["name"], "rate": rate}
            output.write_bytes(wav_bytes(0.6, rate))
            return output
        return run

    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_sovits_clone_uses_first_reference_and_job_payload(self):
        first = self.upload_ref("第一段.wav", 1.2)
        second = self.upload_ref("第二段.wav", 1.5)
        captured = {}

        def fake_stream(state, current, cmd, env):
            captured["cmd"] = cmd
            captured["env"] = env
            if "audio_setup.py" in " ".join(cmd):
                captured["setup"] = cmd
                return 0, ""
            job = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
            captured["job"] = job
            current.update(progress=80, message="模型已加载，正在克隆音色并合成语音…")
            Path(job["output"]).write_bytes(wav_bytes(0.75, 32000))
            return 0, ""

        with patch("webui.audio_backend._normalize_sovits_reference", side_effect=self.fake_normalize(captured)), \
             patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            response = self.client.post("/api/audio/tts", json={
                "engine": "sovits", "text": "你好，这是 GPT-SoVITS 克隆语音。",
                "refs": [first["id"], second["id"]], "ref_text": "这是第一段参考的台词。",
                "text_lang": "zh", "prompt_lang": "zh", "speed_factor": 1.1,
                "temperature": 0.85, "top_k": 20, "repetition_penalty": 1.4, "seed": 1234,
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(captured["normalized"], {"name": "第一段.wav", "rate": 32000})
        self.assertNotIn("setup", captured)
        cmd = captured["cmd"]
        self.assertEqual(cmd[1:3], ["-u", str((Path(audio.HERE) / "sovits_worker.py").resolve())])
        self.assertIn(str((self.root / "extensions/audio-studio/sovits").resolve()), captured["env"]["PYTHONPATH"])
        self.assertNotIn("TORCH_FORCE_WEIGHTS_ONLY_LOAD", captured["env"])
        job = captured["job"]
        self.assertEqual(job["checkout"], str((self.root / "extensions/audio-studio/sovits").resolve()))
        self.assertEqual(job["text"], "你好，这是 GPT-SoVITS 克隆语音。")
        self.assertEqual(job["text_lang"], "zh")
        self.assertEqual(job["prompt_text"], "这是第一段参考的台词。")
        self.assertEqual(job["prompt_lang"], "zh")
        self.assertEqual(job["speed_factor"], 1.1)
        self.assertEqual(job["temperature"], 0.85)
        self.assertEqual(job["top_k"], 20)
        self.assertEqual(job["repetition_penalty"], 1.4)
        self.assertEqual(job["seed"], 1234)
        self.assertTrue(job["reference"].endswith("reference.wav"))
        status = self.status()
        self.assertEqual(status["state"], "done")
        self.assertEqual(status["message"], "GPT-SoVITS 克隆语音已生成")
        meta = status["outputs"][0]
        self.assertEqual(meta["kind"], "tts")
        self.assertEqual(meta["engine"], "sovits")
        self.assertEqual(meta["engine_version"], "v2")
        self.assertEqual(meta["refs"], ["第一段.wav"])
        self.assertEqual(meta["ref_text"], "这是第一段参考的台词。")
        self.assertEqual(meta["prompt_mode"], "text")
        self.assertEqual(meta["sample_rate"], 32000)
        self.assertEqual(meta["voice_name"], "GPT-SoVITS v2 零样本克隆")
        self.assertAlmostEqual(meta["duration"], 0.75, places=2)
        output = self.client.get(meta["url"])
        self.assertEqual(output.status_code, 200)
        self.assertEqual(output.headers["content-type"], "audio/wav")

    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_sovits_text_free_mode_and_lazy_asset_download(self):
        ref = self.upload_ref()
        captured = {"calls": []}

        def fake_stream(state, current, cmd, env):
            captured["calls"].append(cmd)
            if "audio_setup.py" in " ".join(cmd):
                self.assertIn("--sovits-assets-only", cmd)
                return 0, ""
            job = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
            captured["job"] = job
            Path(job["output"]).write_bytes(wav_bytes(0.5, 32000))
            return 0, ""

        with patch("webui.audio_backend.sovits_assets_ready", return_value=False), \
             patch("webui.audio_backend._normalize_sovits_reference", side_effect=self.fake_normalize(captured)), \
             patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            self.assertFalse(self.status()["runtime"]["sovits_assets"])
            self.assertFalse(self.status()["runtime"]["sovits_ready"])
            response = self.client.post("/api/audio/tts", json={
                "engine": "sovits", "text": "无需参考台词也能合成。", "refs": [ref["id"]],
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(captured["calls"]), 2)
        self.assertEqual(captured["job"]["prompt_text"], "")
        self.assertEqual(captured["job"]["text_lang"], "auto")
        self.assertEqual(captured["job"]["seed"], -1)
        meta = self.status()["outputs"][0]
        self.assertEqual(meta["prompt_mode"], "text_free")
        self.assertEqual(meta["ref_text"], "")

    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_sovits_validation_and_runtime_guard(self):
        ref = self.upload_ref()
        base = {"engine": "sovits", "text": "测试", "refs": [ref["id"]]}
        self.assertEqual(self.client.post("/api/audio/tts", json={**base, "text_lang": "klingon"}).status_code, 422)
        self.assertEqual(self.client.post("/api/audio/tts", json={**base, "prompt_lang": "de"}).status_code, 422)
        self.assertEqual(self.client.post("/api/audio/tts", json={**base, "speed_factor": 9}).status_code, 422)
        self.assertEqual(self.client.post("/api/audio/tts", json={**base, "top_k": 0}).status_code, 422)
        self.assertEqual(self.client.post("/api/audio/tts", json={**base, "seed": -2}).status_code, 422)
        with patch("webui.audio_backend.sovits_runtime_ready", return_value=False):
            response = self.client.post("/api/audio/tts", json=base)
        self.assertEqual(response.status_code, 409)
        self.assertIn("GPT-SoVITS", response.json()["detail"])

    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_qwen_clone_icl_and_xvector_modes(self):
        ref = self.upload_ref("qwen-ref.wav", 1.4)
        captured = {}

        def fake_stream(state, current, cmd, env):
            captured["cmd"] = cmd
            captured["env"] = env
            job = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
            captured["job"] = job
            Path(job["output"]).write_bytes(wav_bytes(0.8, 24000))
            return 0, ""

        payload = {
            "engine": "qwen", "qwen_model": "0.6B", "text": "Hello from Qwen3-TTS.",
            "refs": [ref["id"]], "ref_text": "This is the reference transcript.",
            "text_lang": "en", "temperature": 0.9, "top_k": 50,
            "repetition_penalty": 1.05, "seed": 7,
        }
        with patch("webui.audio_backend._normalize_sovits_reference", side_effect=self.fake_normalize(captured)), \
             patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            response = self.client.post("/api/audio/tts", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(captured["normalized"], {"name": "qwen-ref.wav", "rate": 24000})
        self.assertEqual(captured["cmd"][1:3], ["-u", str((Path(audio.HERE) / "qwen_worker.py").resolve())])
        self.assertEqual(captured["env"]["HF_HUB_OFFLINE"], "1")
        self.assertEqual(captured["env"]["TRANSFORMERS_OFFLINE"], "1")
        job = captured["job"]
        self.assertEqual(job["language"], "en")
        self.assertEqual(job["ref_text"], "This is the reference transcript.")
        self.assertFalse(job["x_vector_only_mode"])
        self.assertEqual(job["model"], "0.6B")
        self.assertEqual(job["model_dir"], str((self.root / "extensions/audio-studio/models/Qwen3-TTS-12Hz-0.6B-Base").resolve()))
        self.assertEqual((job["temperature"], job["top_k"], job["repetition_penalty"], job["seed"]), (0.9, 50, 1.05, 7))
        status = self.status()
        self.assertEqual(status["message"], "Qwen3-TTS 克隆语音已生成")
        meta = status["outputs"][0]
        self.assertEqual(meta["engine"], "qwen")
        self.assertEqual(meta["engine_version"], "0.6B")
        self.assertEqual(meta["prompt_mode"], "icl")
        self.assertEqual(meta["refs"], ["qwen-ref.wav"])
        self.assertEqual(meta["sample_rate"], 24000)
        self.assertAlmostEqual(meta["duration"], 0.8, places=2)

        # No transcript -> x_vector_only_mode (speaker embedding only).
        with patch("webui.audio_backend._normalize_sovits_reference", side_effect=self.fake_normalize(captured)), \
             patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            response = self.client.post("/api/audio/tts", json={
                "engine": "qwen", "qwen_model": "0.6B", "text": "只用声纹。", "refs": [ref["id"]], "text_lang": "zh",
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(captured["job"]["language"], "zh")
        self.assertEqual(captured["job"]["ref_text"], "")
        self.assertTrue(captured["job"]["x_vector_only_mode"])
        outputs = self.status()["outputs"]
        self.assertEqual(len(outputs), 2)
        self.assertEqual(outputs[0]["prompt_mode"], "x_vector_only")
        self.assertEqual(outputs[0]["voice_name"], "Qwen3-TTS 0.6B 零样本克隆")

    @patch.object(AppState, "run_worker", lambda self, kind, worker: worker())
    def test_qwen_1_7b_lazy_model_download_and_validation(self):
        ref = self.upload_ref()
        calls = []

        def model_ready(work, tag="0.6B"):
            return tag == "0.6B"

        def fake_stream(state, current, cmd, env):
            calls.append(cmd)
            if "audio_setup.py" in " ".join(cmd):
                return 0, ""
            job = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
            self.assertTrue(job["model_dir"].endswith("Qwen3-TTS-12Hz-1.7B-Base"))
            Path(job["output"]).write_bytes(wav_bytes(0.4, 24000))
            return 0, ""

        with patch("webui.audio_backend.qwen_model_ready", side_effect=model_ready), \
             patch("webui.audio_backend._normalize_sovits_reference", side_effect=self.fake_normalize({})), \
             patch("webui.audio_backend._stream_process", side_effect=fake_stream):
            status = self.status()
            self.assertEqual(status["runtime"]["qwen_models"], {"0.6B": True, "1.7B": False})
            self.assertTrue(status["runtime"]["qwen_ready"])
            response = self.client.post("/api/audio/tts", json={
                "engine": "qwen", "qwen_model": "1.7B", "text": "用更大的模型。", "refs": [ref["id"]],
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(calls), 2)
        self.assertIn("audio_setup.py", " ".join(calls[0]))
        self.assertIn("--qwen-model-only", calls[0])
        self.assertEqual(calls[0][-1], "1.7B")
        self.assertIn("qwen_worker.py", " ".join(calls[1]))
        meta = self.status()["outputs"][0]
        self.assertEqual(meta["engine_version"], "1.7B")

        base = {"engine": "qwen", "text": "测试", "refs": [ref["id"]]}
        self.assertEqual(self.client.post("/api/audio/tts", json={**base, "text_lang": "yue"}).status_code, 422)
        self.assertEqual(self.client.post("/api/audio/tts", json={**base, "qwen_model": "3B"}).status_code, 422)
        self.assertEqual(self.client.post("/api/audio/tts", json={**base, "top_k": 101}).status_code, 422)
        with patch("webui.audio_backend.qwen_runtime_ready", return_value=False):
            response = self.client.post("/api/audio/tts", json=base)
        self.assertEqual(response.status_code, 409)
        self.assertIn("Qwen3-TTS", response.json()["detail"])

    def test_status_reports_all_four_engines_and_legacy_output_label(self):
        folder = self.root / "output_audio"
        folder.mkdir()
        legacy = folder / "tts-0000000000000000.wav"
        legacy.write_bytes(wav_bytes(0.4, 48000))
        legacy.with_suffix(".json").write_text('{"text":"旧成品"}', encoding="utf-8")
        data = self.status()
        runtime = data["runtime"]
        for key in ("sovits_runtime", "sovits_assets", "sovits_ready", "qwen_runtime", "qwen_ready", "all_ready", "ready"):
            self.assertTrue(runtime[key], key)
        self.assertEqual(runtime["qwen_models"], {"0.6B": True, "1.7B": True})
        self.assertEqual(runtime["engines"], {"sovits": True, "qwen": True, "voxcpm": True, "rvc": True})
        self.assertEqual(runtime["sovits_commit"], audio_setup.SOVITS_COMMIT)
        self.assertEqual(runtime["qwen_commit"], audio_setup.QWEN_COMMIT)
        self.assertEqual(data["outputs"][0]["name"], legacy.name)
        self.assertNotIn("engine", data["outputs"][0])
        html = self.client.get("/").text
        self.assertIn('id="audioEngine"', html)
        self.assertIn('value="qwen"', html)
        self.assertIn('id="audioQwenFields"', html)
        script = self.client.get("/audio.js").text
        self.assertIn("Qwen3-TTS", script)
        self.assertIn("syncEngineFields", script)
        self.assertIn("GPT-SoVITS", script)


class WorkerUnitTests(unittest.TestCase):
    def test_sovits_worker_config_and_inputs(self):
        checkout = Path("/opt/audio/sovits")
        configs = sovits_worker.build_configs(checkout, "cuda")
        custom = configs["custom"]
        self.assertEqual(custom["version"], "v2")
        self.assertEqual(custom["device"], "cuda")
        self.assertFalse(custom["is_half"])
        self.assertTrue(custom["t2s_weights_path"].startswith(str(checkout)))
        self.assertTrue(custom["t2s_weights_path"].endswith("s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"))
        self.assertTrue(custom["vits_weights_path"].endswith("gsv-v2final-pretrained/s2G2333k.pth"))
        self.assertTrue(custom["bert_base_path"].endswith("chinese-roberta-wwm-ext-large"))
        self.assertTrue(custom["cnhuhbert_base_path"].endswith("chinese-hubert-base"))
        cpu = sovits_worker.build_configs(checkout, "cpu")["custom"]
        self.assertFalse(cpu["is_half"])
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.wav"
            ref.write_bytes(b"RIFF")
            inputs = sovits_worker.build_inputs({
                "text": " 你好 ", "reference": str(ref), "prompt_text": " 参考 ", "text_lang": "zh",
                "prompt_lang": "zh", "speed_factor": 1.2, "temperature": 0.8, "top_k": 12,
                "repetition_penalty": 1.4, "seed": 9,
            })
        self.assertEqual(inputs["text"], "你好")
        self.assertEqual(inputs["prompt_text"], "参考")
        self.assertEqual(inputs["ref_audio_path"], str(ref))
        self.assertEqual(inputs["text_lang"], "zh")
        self.assertEqual(inputs["text_split_method"], "cut5")
        self.assertFalse(inputs["streaming_mode"])
        self.assertEqual(inputs["seed"], 9)
        self.assertEqual(inputs["speed_factor"], 1.2)
        with self.assertRaises(ValueError):
            sovits_worker.build_inputs({"text": "", "reference": "/nope.wav"})
        with self.assertRaises(ValueError):
            sovits_worker.build_inputs({"text": "x", "reference": "/definitely/missing.wav"})

    def test_resolve_device_and_friendly_errors(self):
        class FakeCuda:
            def __init__(self, ok):
                self.ok = ok

            def is_available(self):
                return self.ok

        class FakeTorch:
            def __init__(self, ok):
                self.cuda = FakeCuda(ok)

        for worker in (sovits_worker, qwen_worker):
            self.assertEqual(worker.resolve_device(FakeTorch(True), "auto"), "cuda" if worker is sovits_worker else "cuda:0")
            self.assertEqual(worker.resolve_device(FakeTorch(False), "auto"), "cpu")
            self.assertEqual(worker.resolve_device(FakeTorch(True), "cuda:1"), "cuda:1")
            self.assertEqual(worker.resolve_device(FakeTorch(False), "cuda"), "cpu")
            self.assertEqual(worker.resolve_device(FakeTorch(True), "cpu"), "cpu")
        self.assertIn("显存不足", sovits_worker.friendly_error(RuntimeError("CUDA out of memory")))
        self.assertIn("显存不足", qwen_worker.friendly_error(RuntimeError("torch.OutOfMemoryError: CUDA out of memory")))
        self.assertIn("缺少依赖", qwen_worker.friendly_error(ModuleNotFoundError("No module named 'x'")))
        self.assertEqual(sovits_worker.friendly_error(ValueError("bad input\nlast line")), "last line")

    def test_qwen_worker_request_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.wav"
            ref.write_bytes(b"RIFF")
            model = Path(tmp) / "model"
            model.mkdir()
            req = qwen_worker.build_request({
                "text": " Hello ", "reference": str(ref), "model_dir": str(model), "language": "ja",
                "ref_text": " こんにちは ", "top_k": 50, "temperature": 0.9, "repetition_penalty": 1.05, "seed": -1,
            })
            self.assertEqual(req["language"], "Japanese")
            self.assertEqual(req["text"], "Hello")
            self.assertEqual(req["ref_text"], "こんにちは")
            self.assertFalse(req["x_vector_only_mode"])
            auto = qwen_worker.build_request({"text": "x", "reference": str(ref), "model_dir": str(model)})
            self.assertEqual(auto["language"], "Auto")
            self.assertIsNone(auto["ref_text"])
            self.assertTrue(auto["x_vector_only_mode"])
            with self.assertRaises(ValueError):
                qwen_worker.build_request({"text": "x", "reference": str(ref), "model_dir": str(model), "language": "yue"})
            with self.assertRaises(ValueError):
                qwen_worker.build_request({"text": "x", "reference": str(ref), "model_dir": str(Path(tmp) / "missing")})
        self.assertEqual(qwen_worker.LANGUAGE_NAMES["pt"], "Portuguese")
        self.assertEqual(qwen_worker.LANGUAGE_NAMES["it"], "Italian")
        self.assertEqual(len(qwen_worker.LANGUAGE_NAMES), 11)

    def test_worker_main_reports_protocol_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "job.json"
            bad.write_text("{not json", encoding="utf-8")
            for worker in (sovits_worker, qwen_worker):
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = worker.main([str(bad)])
                self.assertEqual(code, 1)
                self.assertTrue(out.getvalue().startswith("AUDIO_ERROR:"), out.getvalue())

    @staticmethod
    def _fake_soundfile():
        import numpy as np

        module = types.ModuleType("soundfile")

        def write(path, data, samplerate, format=None, subtype=None):
            array = np.asarray(data)
            if np.issubdtype(array.dtype, np.floating):
                array = np.clip(array, -1.0, 1.0) * 32767.0
            pcm = array.astype(np.int16).reshape(-1)
            with wave.open(str(path), "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(int(samplerate))
                writer.writeframes(pcm.tobytes())

        module.write = write
        return module

    def test_sovits_worker_run_job_restores_config_and_writes_wav(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            checkout = tmp / "sovits"
            (checkout / "GPT_SoVITS/TTS_infer_pack").mkdir(parents=True)
            (checkout / "GPT_SoVITS/TTS_infer_pack/TTS.py").write_text("# upstream entry\n")
            config_file = checkout / "GPT_SoVITS/configs/tts_infer.yaml"
            config_file.parent.mkdir(parents=True)
            config_file.write_text("original: true\n")
            reference = tmp / "reference.wav"
            reference.write_bytes(wav_bytes(0.3, 32000))
            output = tmp / "output.wav"
            captured = {}

            class FakeConfig:
                def __init__(self, configs):
                    captured["configs"] = configs

            class FakeTTS:
                def __init__(self, config):
                    self.config = config
                    # Upstream rewrites this tracked file while loading weights.
                    config_file.write_text("custom: rewritten\n")

                def run(self, inputs):
                    captured["inputs"] = inputs
                    yield 32000, np.full(3200, 1000, dtype=np.int16)

            class FailingTTS(FakeTTS):
                def run(self, inputs):
                    raise RuntimeError("synthesis exploded")
                    yield  # pragma: no cover

            def fake_modules(tts_class):
                package = types.ModuleType("GPT_SoVITS")
                package.__path__ = []
                sub = types.ModuleType("GPT_SoVITS.TTS_infer_pack")
                sub.__path__ = []
                entry = types.ModuleType("GPT_SoVITS.TTS_infer_pack.TTS")
                entry.TTS = tts_class
                entry.TTS_Config = FakeConfig
                torch = types.ModuleType("torch")
                torch.cuda = types.SimpleNamespace(is_available=lambda: False)
                return {
                    "torch": torch, "soundfile": self._fake_soundfile(),
                    "GPT_SoVITS": package, "GPT_SoVITS.TTS_infer_pack": sub, "GPT_SoVITS.TTS_infer_pack.TTS": entry,
                }

            job = {
                "checkout": str(checkout), "output": str(output), "reference": str(reference),
                "text": "你好", "text_lang": "zh", "prompt_text": "参考", "prompt_lang": "zh",
                "speed_factor": 1.1, "temperature": 0.9, "top_k": 18, "repetition_penalty": 1.3, "seed": 5,
            }
            old_cwd = os.getcwd()
            try:
                with patch.dict(sys.modules, fake_modules(FakeTTS)), \
                     contextlib.redirect_stdout(io.StringIO()) as out:
                    sovits_worker.run_job(job)
                self.assertEqual(config_file.read_text(), "original: true\n")
                self.assertEqual(captured["configs"]["custom"]["version"], "v2")
                self.assertEqual(captured["configs"]["custom"]["device"], "cpu")
                self.assertFalse(captured["configs"]["custom"]["is_half"])
                inputs = captured["inputs"]
                self.assertEqual(inputs["text"], "你好")
                self.assertEqual(inputs["prompt_text"], "参考")
                self.assertEqual(inputs["top_k"], 18)
                self.assertEqual(inputs["seed"], 5)
                self.assertEqual(inputs["speed_factor"], 1.1)
                self.assertEqual(inputs["ref_audio_path"], str(reference))
                self.assertEqual(inputs["text_split_method"], "cut5")
                with wave.open(str(output), "rb") as reader:
                    self.assertEqual((reader.getnchannels(), reader.getsampwidth(), reader.getframerate()), (1, 2, 32000))
                    self.assertEqual(reader.getnframes(), 3200)
                self.assertIn("AUDIO:97:", out.getvalue())
                # A failing model run still restores the tracked upstream config.
                output.unlink()
                out_err = io.StringIO()
                with patch.dict(sys.modules, fake_modules(FailingTTS)), \
                     contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(out_err), \
                     self.assertRaises(RuntimeError):
                    sovits_worker.run_job(job)
                self.assertEqual(config_file.read_text(), "original: true\n")
                self.assertFalse(output.exists())
            finally:
                os.chdir(old_cwd)

    def test_qwen_worker_run_job_maps_request_and_writes_wav(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            reference = tmp / "reference.wav"
            reference.write_bytes(wav_bytes(0.3, 24000))
            model_dir = tmp / "Qwen3-TTS-12Hz-0.6B-Base"
            model_dir.mkdir()
            output = tmp / "output.wav"
            captured = {}

            class FakeCuda:
                def is_available(self):
                    return True

                def is_bf16_supported(self):
                    return True

                def manual_seed_all(self, seed):
                    captured["cuda_seed"] = seed

            torch = types.ModuleType("torch")
            torch.cuda = FakeCuda()
            torch.bfloat16, torch.float16, torch.float32 = "bf16", "fp16", "fp32"
            torch.manual_seed = lambda seed: captured.setdefault("seed", seed)

            class FakeModel:
                @classmethod
                def from_pretrained(cls, path, **kwargs):
                    captured["load"] = (path, kwargs)
                    return cls()

                def generate_voice_clone(self, **kwargs):
                    captured["generate"] = kwargs
                    return [np.full(2400, 0.25, dtype=np.float32)], 24000

            qwen_pkg = types.ModuleType("qwen_tts")
            qwen_pkg.Qwen3TTSModel = FakeModel
            job = {
                "text": "こんにちは", "language": "ja", "reference": str(reference), "ref_text": "参考台词",
                "model_dir": str(model_dir), "temperature": 0.9, "top_k": 50,
                "repetition_penalty": 1.05, "seed": 9, "output": str(output),
            }
            with patch.dict(sys.modules, {"torch": torch, "qwen_tts": qwen_pkg, "soundfile": self._fake_soundfile()}), \
                 contextlib.redirect_stdout(io.StringIO()) as out:
                qwen_worker.run_job(job)
            self.assertEqual(captured["load"], (str(model_dir), {"device_map": "cuda:0", "dtype": "bf16"}))
            self.assertEqual(captured["seed"], 9)
            self.assertEqual(captured["cuda_seed"], 9)
            generate = captured["generate"]
            self.assertEqual(generate["text"], "こんにちは")
            self.assertEqual(generate["language"], "Japanese")
            self.assertEqual(generate["ref_audio"], str(reference))
            self.assertEqual(generate["ref_text"], "参考台词")
            self.assertFalse(generate["x_vector_only_mode"])
            self.assertEqual((generate["top_k"], generate["top_p"], generate["temperature"], generate["repetition_penalty"]), (50, 1.0, 0.9, 1.05))
            self.assertTrue(generate["do_sample"])
            self.assertEqual(generate["max_new_tokens"], 2048)
            with wave.open(str(output), "rb") as reader:
                self.assertEqual((reader.getnchannels(), reader.getsampwidth(), reader.getframerate()), (1, 2, 24000))
                self.assertEqual(reader.getnframes(), 2400)
            self.assertIn("AUDIO:97:", out.getvalue())


class SetupUnitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.work = self.root / "extensions/audio-studio"

    def _fake_runtime(self, subdir, python_rel, entry_rel, marker, payload):
        base = self.work / subdir
        python = base / ".venv/bin/python"
        python.parent.mkdir(parents=True, exist_ok=True)
        python.symlink_to(sys.executable)
        entry = base / entry_rel
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_text("# entry\n")
        audio_setup._write_marker(base / marker, payload)
        return base, python

    def test_sovits_runtime_marker_validation(self):
        base, python = self._fake_runtime(
            "sovits", ".venv/bin/python", "GPT_SoVITS/TTS_infer_pack/TTS.py", ".ready",
            {"engine": "sovits", "commit": audio_setup.SOVITS_COMMIT, "version": "v2"},
        )
        self.assertTrue(audio_setup.sovits_runtime_ready(self.work))
        audio_setup._write_marker(base / ".ready", {"engine": "sovits", "commit": "old", "version": "v2"})
        self.assertFalse(audio_setup.sovits_runtime_ready(self.work))
        audio_setup._write_marker(base / ".ready", {"engine": "sovits", "commit": audio_setup.SOVITS_COMMIT, "version": "v1"})
        self.assertFalse(audio_setup.sovits_runtime_ready(self.work))
        audio_setup._write_marker(base / ".ready", {"engine": "sovits", "commit": audio_setup.SOVITS_COMMIT, "version": "v2"})
        python.unlink()
        self.assertFalse(audio_setup.sovits_runtime_ready(self.work))

    def test_qwen_runtime_marker_validation(self):
        base, _python = self._fake_runtime(
            "qwen", ".venv/bin/python", "qwen_tts/__init__.py", ".ready",
            {"engine": "qwen", "commit": audio_setup.QWEN_COMMIT},
        )
        self.assertTrue(audio_setup.qwen_runtime_ready(self.work))
        audio_setup._write_marker(base / ".ready", {"engine": "qwen", "commit": "old"})
        self.assertFalse(audio_setup.qwen_runtime_ready(self.work))

    def test_sovits_asset_readiness(self):
        base = self.work / "sovits"
        checkout = base / "GPT_SoVITS"
        with patch.object(audio_setup, "SOVITS_PRETRAINED_FILES", {"pretrained_models/a.bin": (10, "x" * 64)}), \
             patch.object(audio_setup, "SOVITS_G2PW_SIZE", 20):
            self.assertFalse(audio_setup.sovits_assets_ready(self.work))
            (checkout / "pretrained_models").mkdir(parents=True)
            (checkout / "pretrained_models/a.bin").write_bytes(b"0123456789")
            g2pw = checkout / "text/G2PWModel"
            g2pw.mkdir(parents=True)
            (g2pw / "config.py").write_text("x")
            (g2pw / "g2pW.onnx").write_bytes(b"0" * 20)
            venv = base / ".venv"
            (venv / "nltk_data/corpora/cmudict").mkdir(parents=True)
            (venv / "nltk_data/corpora/cmudict/cmudict").write_text("x")
            site = venv / "lib/python3.11/site-packages/pyopenjtalk/open_jtalk_dic_utf_8-1.11"
            site.mkdir(parents=True)
            (site / "sys.dic").write_bytes(b"dic")
            self.assertTrue(audio_setup.sovits_core_assets_ready(self.work))
            self.assertFalse(audio_setup.sovits_assets_ready(self.work))  # marker still missing
            (base / ".assets.ready").write_text("ok")
            self.assertTrue(audio_setup.sovits_assets_ready(self.work))
            (checkout / "pretrained_models/a.bin").write_bytes(b"short")
            self.assertFalse(audio_setup.sovits_assets_ready(self.work))
            (checkout / "pretrained_models/a.bin").write_bytes(b"0123456789")
            (site / "sys.dic").unlink()
            self.assertFalse(audio_setup.sovits_core_assets_ready(self.work))

    def test_qwen_model_integrity_and_status(self):
        data = b"qwen-weights"
        spec = {
            "repo": "Qwen/fake", "revision": "rev1", "dir": "Qwen3-TTS-Fake", "download_size": len(data),
            "files": {"model.safetensors": (len(data), hashlib.sha256(data).hexdigest())},
        }
        with patch.dict(audio_setup.QWEN_MODELS, {"fake": spec}):
            model = audio_setup.qwen_model_dir(self.work, "fake")
            self.assertEqual(model, self.work / "models/Qwen3-TTS-Fake")
            self.assertFalse(audio_setup.qwen_model_ready(self.work, "fake"))
            model.mkdir(parents=True)
            (model / "model.safetensors").write_bytes(b"x" * len(data))
            self.assertTrue(audio_setup.qwen_model_ready(self.work, "fake"))  # cheap size check
            self.assertEqual(audio_setup.qwen_model_bad(self.work, "fake", full=True), ["model.safetensors"])
            (model / "model.safetensors").write_bytes(data)
            self.assertEqual(audio_setup.qwen_model_bad(self.work, "fake", full=True), [])
            self.assertTrue(audio_setup.qwen_model_ready(self.work, "fake"))
            self.assertFalse(audio_setup.qwen_model_ready(self.work, "unknown"))
        self.assertEqual(set(audio_setup.QWEN_MODELS), {"0.6B", "1.7B"})
        self.assertEqual(audio_setup.QWEN_DEFAULT_MODEL, "0.6B")
        self.assertEqual(audio_setup.SOVITS_VERSION, "v2")
        self.assertEqual(audio_setup.SOVITS_PYTHON, "3.11")
        self.assertEqual(audio_setup.QWEN_PYTHON, "3.12")

    def test_download_qwen_model_fallback_and_hash_check(self):
        data = b"good-qwen-bytes"
        spec = {
            "repo": "Qwen/fake", "revision": "rev-pin", "dir": "Qwen3-TTS-Fake", "download_size": len(data),
            "files": {"model.safetensors": (len(data), hashlib.sha256(data).hexdigest())},
        }
        base = self.work / "qwen"
        python = base / ".venv/bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
        target = self.work / "models/Qwen3-TTS-Fake/model.safetensors"
        calls = []

        def fake_run(cmd, *, env, label):
            compile(cmd[2], "<hub download>", "exec")
            self.assertIn("Qwen/fake", cmd[2])
            self.assertIn("rev-pin", cmd[2])
            self.assertEqual(cmd[0], str(python))
            calls.append(env["HF_ENDPOINT"])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"bad" if len(calls) == 1 else data)

        with patch.dict(audio_setup.QWEN_MODELS, {"fake": spec}), \
             patch.object(audio_setup, "_hf_endpoints", return_value=["https://a.example", "https://b.example"]), \
             patch.object(audio_setup, "_run", side_effect=fake_run):
            audio_setup._download_qwen_model(self.root, self.work, "fake")
        self.assertEqual(calls, ["https://a.example", "https://b.example"])
        self.assertTrue((target.parent / ".verified.json").is_file())
        self.assertEqual(target.read_bytes(), data)
        # A corrupt existing file is detected by full hash and removed before retry.
        target.write_bytes(b"corrupt")
        with patch.dict(audio_setup.QWEN_MODELS, {"fake": spec}), \
             patch.object(audio_setup, "_hf_endpoints", return_value=["https://a.example"]), \
             patch.object(audio_setup, "_run", side_effect=lambda cmd, *, env, label: target.write_bytes(data)):
            audio_setup._download_qwen_model(self.root, self.work, "fake")
        self.assertEqual(target.read_bytes(), data)
        with self.assertRaises(RuntimeError), patch.object(audio_setup, "_hf_endpoints", return_value=[]), \
             patch.dict(audio_setup.QWEN_MODELS, {"fake": {**spec, "files": {"model.safetensors": (99, "0" * 64)}}}):
            audio_setup._download_qwen_model(self.root, self.work, "fake")
        self.assertFalse(target.exists())
        with self.assertRaises(RuntimeError):
            audio_setup._download_qwen_model(self.root, self.work, "unknown")

    def test_safe_archive_extraction_rejects_traversal(self):
        dest = self.root / "extract"
        good_zip = self.root / "good.zip"
        with zipfile.ZipFile(good_zip, "w") as bundle:
            bundle.writestr("G2PWModel/config.py", "ok")
            bundle.writestr("G2PWModel/sub/", "")
        audio_setup._safe_extract_zip(good_zip, dest)
        self.assertEqual((dest / "G2PWModel/config.py").read_text(), "ok")
        bad_zip = self.root / "bad.zip"
        with zipfile.ZipFile(bad_zip, "w") as bundle:
            bundle.writestr("../escape.txt", "bad")
        with self.assertRaises(RuntimeError):
            audio_setup._safe_extract_zip(bad_zip, dest)
        self.assertFalse((self.root / "escape.txt").exists())
        good_tar = self.root / "good.tar.gz"
        with tarfile.open(good_tar, "w:gz") as bundle:
            payload = b"dictionary"
            info = tarfile.TarInfo("open_jtalk_dic_utf_8-1.11/sys.dic")
            info.size = len(payload)
            bundle.addfile(info, io.BytesIO(payload))
        audio_setup._safe_extract_tar(good_tar, dest)
        self.assertEqual((dest / "open_jtalk_dic_utf_8-1.11/sys.dic").read_bytes(), b"dictionary")
        bad_tar = self.root / "bad.tar.gz"
        with tarfile.open(bad_tar, "w:gz") as bundle:
            info = tarfile.TarInfo("../../escape2.txt")
            info.size = 3
            bundle.addfile(info, io.BytesIO(b"bad"))
        with self.assertRaises(RuntimeError):
            audio_setup._safe_extract_tar(bad_tar, dest)
        self.assertFalse((self.root / "escape2.txt").exists())

    def test_checkouts_protect_unknown_directories(self):
        for name, func in (
            ("sovits", audio_setup._git_checkout_sovits),
            ("qwen", audio_setup._git_checkout_qwen),
        ):
            folder = self.root / name
            folder.mkdir()
            keep = folder / "user-file"
            keep.write_text("keep")
            with self.assertRaises(RuntimeError), patch.object(audio_setup, "_run", side_effect=AssertionError):
                func(folder, self.root)
            self.assertEqual(keep.read_text(), "keep")

    def test_sovits_archive_downloads_pinned_revision(self):
        data = b"lexicon"
        spec = ("tiny.zip", len(data), hashlib.sha256(data).hexdigest())
        urls = []

        def fake_download(url, dest, size, digest):
            urls.append(url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)

        with patch.object(audio_setup, "_hf_endpoints", return_value=["https://hf.example"]), \
             patch.object(audio_setup, "_download_verified", side_effect=fake_download):
            archive = audio_setup._sovits_archive(self.root, self.work, spec)
        self.assertEqual(
            urls,
            [f"https://hf.example/{audio_setup.SOVITS_HF_REPO}/resolve/{audio_setup.SOVITS_HF_REVISION}/tiny.zip"],
        )
        self.assertEqual(archive.read_bytes(), data)

    def test_install_orchestration_runs_all_engines(self):
        with patch("webui.audio_setup.studio_dir", return_value=self.work), \
             patch("webui.audio_setup._ensure_ffmpeg") as ffmpeg, \
             patch("webui.audio_setup._install_tts") as tts, \
             patch("webui.audio_setup._download_tts_model") as vox_model, \
             patch("webui.audio_setup._install_rvc") as rvc, \
             patch("webui.audio_setup._install_sovits") as sovits, \
             patch("webui.audio_setup._install_sovits_assets") as sovits_assets, \
             patch("webui.audio_setup._install_qwen") as qwen, \
             patch("webui.audio_setup._download_qwen_model") as qwen_model:
            audio_setup.install(self.root)
        ffmpeg.assert_called_once()
        tts.assert_called_once()
        vox_model.assert_called_once()
        rvc.assert_called_once()
        sovits.assert_called_once()
        sovits_assets.assert_called_once()
        qwen.assert_called_once()
        qwen_model.assert_called_once_with(self.root.resolve(), self.work, "0.6B")

        with patch("webui.audio_setup.studio_dir", return_value=self.work), \
             patch("webui.audio_setup._ensure_ffmpeg"), \
             patch("webui.audio_setup._install_tts") as tts, \
             patch("webui.audio_setup._download_tts_model") as vox_model, \
             patch("webui.audio_setup._install_rvc") as rvc, \
             patch("webui.audio_setup._install_sovits") as sovits, \
             patch("webui.audio_setup._install_sovits_assets") as sovits_assets, \
             patch("webui.audio_setup._install_qwen") as qwen, \
             patch("webui.audio_setup._download_qwen_model") as qwen_model:
            audio_setup.install(self.root, skip_tts=True, skip_rvc=True, skip_sovits=True, skip_qwen=True)
        tts.assert_not_called()
        rvc.assert_not_called()
        sovits.assert_not_called()
        qwen.assert_not_called()
        qwen_model.assert_not_called()
        sovits_assets.assert_not_called()
        vox_model.assert_not_called()

    def test_install_continues_after_one_engine_fails(self):
        with patch("webui.audio_setup.studio_dir", return_value=self.work), \
             patch("webui.audio_setup._ensure_ffmpeg"), \
             patch("webui.audio_setup._install_tts", side_effect=RuntimeError("tts broken")), \
             patch("webui.audio_setup._download_tts_model") as vox_model, \
             patch("webui.audio_setup._install_rvc") as rvc, \
             patch("webui.audio_setup._install_sovits") as sovits, \
             patch("webui.audio_setup._install_sovits_assets") as sovits_assets, \
             patch("webui.audio_setup._install_qwen") as qwen, \
             patch("webui.audio_setup._download_qwen_model") as qwen_model, \
             contextlib.redirect_stdout(io.StringIO()), \
             self.assertRaises(RuntimeError) as caught:
            audio_setup.install(self.root)
        message = str(caught.exception)
        self.assertIn("部分语音引擎安装未完成", message)
        self.assertIn("VoxCPM2: tts broken", message)
        vox_model.assert_not_called()
        rvc.assert_called_once()
        sovits.assert_called_once()
        sovits_assets.assert_called_once()
        qwen.assert_called_once()
        qwen_model.assert_called_once()


if __name__ == "__main__":
    unittest.main()
