import base64
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from webui import gem_backend, gem_setup, gem_snapref, gem_worker
from webui.app import AppState, create_app


class SnapRefAssetTests(unittest.TestCase):
    def test_vendored_runtime_matches_pinned_upstream_commit(self):
        folder = Path(gem_snapref.__file__).with_name("snapref_runtime")
        for name, digest in gem_snapref.RUNTIME_FILES.items():
            with self.subTest(name=name):
                self.assertEqual(
                    hashlib.sha256((folder / name).read_bytes()).hexdigest(), digest
                )
        self.assertIn("Apache License", (folder / "LICENSE").read_text())
        self.assertIn(gem_snapref.UPSTREAM_COMMIT, (folder / "UPSTREAM.md").read_text())

    def test_adapter_matches_published_release(self):
        self.assertEqual(
            gem_snapref.adapter_entry(),
            (
                "loras",
                "snapref_v3.safetensors",
                763737160,
                "bb386052eb97e8339c26711c05d297fbd5e7e555dedf29ab2f01542b62bbc655",
            ),
        )
        self.assertEqual(
            gem_snapref.remote_route("loras", gem_snapref.ADAPTER),
            "0ppxnhximxr/snapref-v3/resolve/main/snapref_v3.safetensors",
        )
        self.assertEqual(gem_setup.ASSETS[-1], gem_snapref.adapter_entry())
        self.assertEqual(len(gem_setup.FILES), 3)
        self.assertEqual(
            gem_snapref.remote_route("diffusion_models", gem_setup.FILES[0][1]),
            "zamay/Anima-Gem-2.9B/resolve/main/" + gem_setup.FILES[0][1],
        )
        self.assertEqual(
            gem_snapref.remote_route("vae", "qwen_image_vae.safetensors"),
            "circlestone-labs/Anima/resolve/main/split_files/vae/qwen_image_vae.safetensors",
        )

    def test_installer_reuses_or_downloads_adapter_under_loras(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        payload = b"snapref-v3-test-payload"
        entry = (
            "loras",
            gem_snapref.ADAPTER,
            len(payload),
            hashlib.sha256(payload).hexdigest(),
        )
        source = root / "sd-models/anima" / gem_snapref.ADAPTER
        source.parent.mkdir(parents=True)
        source.write_bytes(payload)
        models = root / "sd-models/anima-gem"
        with patch.object(gem_setup, "download") as fetch:
            gem_setup.prepare_asset(root, models, entry)
            target = models / "loras" / gem_snapref.ADAPTER
            self.assertTrue(target.is_symlink())
            self.assertTrue(target.samefile(source))
            fetch.assert_not_called()
        self.assertTrue(gem_setup.matching(target, len(payload), entry[-1]))

    def test_runtime_record_requires_adapter_stamp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        comfy = root / "comfy"
        (comfy / "nodes.py").parent.mkdir(parents=True)
        (comfy / "nodes.py").write_text("")
        models = root / "models"
        stamps = {}
        for kind, name, *_ in gem_setup.ASSETS:
            path = models / kind / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            stamps[name] = gem_setup.stamp(path)
        info = {
            "version": gem_setup.REV,
            "python": sys.executable,
            "comfy": str(comfy),
            "models": str(models),
            "stamps": stamps,
        }
        config = root / "config/gem_runtime.json"
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps(info))
        self.assertIsNotNone(gem_setup.configured(root))
        # An older checkpoint can have the same size, but cannot satisfy this release.
        previous = stamps.copy()
        previous["Anima-Gem-2.9B-v1.safetensors"] = previous.pop(gem_setup.FILES[0][1])
        config.write_text(json.dumps(dict(info, stamps=previous)))
        self.assertIsNone(gem_setup.configured(root))
        # Records written before SnapRef existed must trigger the opt-in install path.
        old = dict(info, stamps={k: v for k, v in stamps.items() if k != gem_snapref.ADAPTER})
        config.write_text(json.dumps(old))
        self.assertIsNone(gem_setup.configured(root))
        (models / "loras" / gem_snapref.ADAPTER).write_bytes(b"other")
        config.write_text(json.dumps(info))
        self.assertIsNone(gem_setup.configured(root))


class SnapRefPlanTests(unittest.TestCase):
    def test_legacy_or_disabled_reference_returns_none(self):
        self.assertIsNone(gem_snapref.snapref_plan({"reference": "a.jpg"}))
        self.assertIsNone(
            gem_snapref.snapref_plan(
                {"ref_engine": "img2img", "reference": "a.jpg", "snap_strength": 1.0}
            )
        )
        self.assertIsNone(
            gem_snapref.snapref_plan(
                {"ref_engine": "snapref", "snap_strength": 0.0}
            )
        )
        self.assertIsNone(
            gem_snapref.snapref_plan(
                {
                    "ref_engine": "snapref",
                    "reference": "a.jpg",
                    "reference_2": "b.jpg",
                    "snap_strength": 0.0,
                    "snap_strength_2": 0.0,
                }
            )
        )

    def test_single_reference_character_and_style(self):
        plan = gem_snapref.snapref_plan(
            {"ref_engine": "snapref", "reference": "a.jpg"}
        )
        self.assertEqual(
            plan,
            {
                "mode": "cs",
                "fidelity": 1.0,
                "two_characters": False,
                "refs": [("a.jpg", 1.0)],
            },
        )
        for mode in gem_snapref.MODES:
            with self.subTest(mode=mode):
                plan = gem_snapref.snapref_plan(
                    {
                        "ref_engine": "snapref",
                        "reference": "a.jpg",
                        "snap_mode": mode,
                        "snap_strength": 1.35,
                        "snap_fidelity": 0.6,
                    }
                )
                self.assertEqual(plan["mode"], mode)
                self.assertEqual(plan["refs"], [("a.jpg", 1.35)])
                self.assertEqual(plan["fidelity"], 0.6)
                self.assertFalse(plan["two_characters"])

    def test_two_references_and_two_characters(self):
        job = {
            "ref_engine": "snapref",
            "reference": "a.jpg",
            "reference_2": "b.jpg",
            "snap_mode": "cs",
            "snap_strength": 1.25,
            "snap_strength_2": 0.4,
            "snap_fidelity": 0.75,
            "snap_two": True,
        }
        self.assertEqual(
            gem_snapref.snapref_plan(job),
            {
                "mode": "cs",
                "fidelity": 0.75,
                "two_characters": True,
                "refs": [("a.jpg", 1.25), ("b.jpg", 0.4)],
            },
        )
        # Several views of one character stay a plain multi-reference request.
        self.assertFalse(
            gem_snapref.snapref_plan(dict(job, snap_two=False))["two_characters"]
        )
        # Style never reads a character, so the two-character branch stays off and mixed roles are allowed.
        style = gem_snapref.snapref_plan(dict(job, snap_mode="style"))
        self.assertEqual(style["mode"], "style")
        self.assertFalse(style["two_characters"])
        self.assertEqual(style["refs"], [("a.jpg", 1.25), ("b.jpg", 0.4)])
        # A disabled first picture is dropped so the remaining one is still the first SnapRef reference.
        self.assertEqual(
            gem_snapref.snapref_plan(dict(job, snap_strength=0.0))["refs"],
            [("b.jpg", 0.4)],
        )

    def test_out_of_range_values_are_rejected(self):
        base = {"ref_engine": "snapref", "reference": "a.jpg"}
        for change in (
            {"snap_mode": "mix"},
            {"snap_strength": 2.01},
            {"snap_strength": float("nan")},
            {"snap_strength_2": -0.1},
            {"snap_fidelity": 1.01},
            {"snap_fidelity": float("inf")},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                gem_snapref.snapref_plan(dict(base, **change))


class FakeSnapRef:
    calls: ClassVar[list] = []

    def apply(self, **kwargs):
        FakeSnapRef.calls.append(kwargs)
        return ("patched-model",)


class FakeRuntime:
    SnapRef = FakeSnapRef


class SnapRefWorkerTests(unittest.TestCase):
    def setUp(self):
        FakeSnapRef.calls.clear()

    def test_apply_passes_linear_strengths_as_weights(self):
        plan = gem_snapref.snapref_plan(
            {
                "ref_engine": "snapref",
                "reference": "one.jpg",
                "reference_2": "two.jpg",
                "snap_mode": "cs",
                "snap_strength": 1.25,
                "snap_strength_2": 0.4,
                "snap_fidelity": 0.6,
                "snap_two": True,
            }
        )
        seen = []

        def read(path):
            seen.append(path)
            return ("image", path)

        model = gem_worker.apply_snapref(
            "base-model", "clip", "vae", FakeRuntime, plan, read_image=read
        )
        self.assertEqual(model, "patched-model")
        self.assertEqual(seen, ["one.jpg", "two.jpg"])
        self.assertEqual(len(FakeSnapRef.calls), 1)
        call = FakeSnapRef.calls[0]
        self.assertEqual(call["model"], "base-model")
        self.assertEqual(call["clip"], "clip")
        self.assertEqual(call["vae"], "vae")
        self.assertEqual(call["image"], ("image", "one.jpg"))
        self.assertEqual(call["image_2"], ("image", "two.jpg"))
        self.assertEqual(call["adapter"], "snapref_v3.safetensors")
        self.assertEqual(call["mode"], "cs")
        self.assertEqual(call["ref_in_uncond"], False)
        self.assertEqual(call["ref_megapixels"], 1.0)
        # Advanced takes a log-scale global strength; the workbench slider is the simple node's linear weight.
        self.assertEqual(call["strength"], 0.0)
        self.assertEqual((call["weight_1"], call["weight_2"], call["weight_3"]), (1.25, 0.4, 1.0))
        self.assertEqual(call["fidelity"], 0.6)
        self.assertEqual(call["two_characters"], True)
        self.assertEqual(call["ref_caption"], "")
        self.assertEqual(call["multi_layout"], "separate")
        self.assertEqual(call["ref_guidance_on"], False)

    def test_apply_single_reference_leaves_second_slot_empty(self):
        plan = gem_snapref.snapref_plan(
            {"ref_engine": "snapref", "reference": "one.jpg", "snap_strength": 0.5}
        )
        gem_worker.apply_snapref(
            "base", "clip", "vae", FakeRuntime, plan, read_image=lambda path: path
        )
        call = FakeSnapRef.calls[0]
        self.assertEqual(call["image"], "one.jpg")
        self.assertIsNone(call["image_2"])
        self.assertEqual(call["weight_1"], 0.5)
        self.assertEqual(call["weight_2"], 1.0)
        self.assertFalse(call["two_characters"])

    def test_apply_rejects_unexpected_runtime_result(self):
        class Broken:
            def apply(self, **kwargs):
                return "not-a-tuple"

        class BrokenRuntime:
            SnapRef = Broken

        plan = gem_snapref.snapref_plan(
            {"ref_engine": "snapref", "reference": "one.jpg"}
        )
        with self.assertRaises(RuntimeError):
            gem_worker.apply_snapref(
                "base", "clip", "vae", BrokenRuntime, plan, read_image=lambda path: path
            )


class SnapRefApiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)
        self.runtime = {"comfy": str(self.root)}

    def upload(self, color="orange"):
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color).save(buf, "PNG")
        with patch("webui.gem_backend.configured", return_value=self.runtime):
            response = self.client.post(
                "/api/gem/upload",
                json={"data": base64.b64encode(buf.getvalue()).decode()},
            )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["id"]

    def start(self, payload):
        with (
            patch("webui.gem_backend.configured", return_value=self.runtime),
            patch.object(AppState, "run_worker") as worker,
        ):
            response = self.client.post("/api/gem/start", json=payload)
        return response, worker

    def test_job_defaults_keep_legacy_api_and_expose_snapref(self):
        legacy = gem_backend.Job(prompt="cat")
        self.assertEqual(
            (legacy.ref_engine, legacy.snap_mode, legacy.snap_strength, legacy.snap_fidelity),
            ("img2img", "cs", 1.0, 1.0),
        )
        self.assertEqual((legacy.reference, legacy.reference_2, legacy.snap_two), ("", "", False))
        job = gem_backend.Job(
            prompt="cat",
            ref_engine="snapref",
            snap_mode="style",
            snap_strength=0.7,
            snap_strength_2=0.4,
            snap_fidelity=0.8,
            snap_two=False,
        )
        self.assertEqual(
            (job.ref_engine, job.snap_mode, job.snap_strength, job.snap_strength_2, job.snap_fidelity),
            ("snapref", "style", 0.7, 0.4, 0.8),
        )

    def test_plain_generation_still_works_with_snapref_selected(self):
        response, worker = self.start(
            {"prompt": "a cat", "ref_engine": "snapref", "snap_strength": 1.0}
        )
        self.assertEqual(response.status_code, 200, response.text)
        worker.assert_called_once()

    def test_single_and_two_character_snapref_requests(self):
        first = self.upload("orange")
        second = self.upload("blue")
        for payload in (
            {
                "prompt": "sitting at a cafe",
                "ref_engine": "snapref",
                "reference": first,
                "snap_mode": "cs",
                "snap_strength": 1.0,
            },
            {
                "prompt": "walking in snow, 2girls",
                "ref_engine": "snapref",
                "reference": first,
                "reference_2": second,
                "snap_mode": "cs",
                "snap_strength": 1.1,
                "snap_strength_2": 0.9,
                "snap_fidelity": 0.85,
                "snap_two": True,
            },
        ):
            with self.subTest(payload=payload):
                # Each successful start marks its own state running; use a fresh app since the worker is mocked.
                client = TestClient(create_app(self.root))
                try:
                    with (
                        patch("webui.gem_backend.configured", return_value=self.runtime),
                        patch.object(AppState, "run_worker") as worker,
                    ):
                        response = client.post("/api/gem/start", json=payload)
                finally:
                    client.close()
                self.assertEqual(response.status_code, 200, response.text)
                worker.assert_called_once()

    def test_invalid_snapref_combinations_are_rejected_before_queueing(self):
        key = self.upload()
        cases = [
            {"prompt": "x", "ref_engine": "snapref", "snap_mode": "mix"},
            {"prompt": "x", "ref_engine": "snapref", "snap_strength": 2.5},
            {"prompt": "x", "ref_engine": "snapref", "snap_strength": -0.1},
            {"prompt": "x", "ref_engine": "snapref", "snap_fidelity": 1.2},
            {"prompt": "x", "ref_engine": "snapref", "snap_mode": "style", "snap_two": True, "reference": key, "reference_2": key},
            {"prompt": "x", "ref_engine": "snapref", "snap_two": True, "reference": key, "snap_mode": "cs"},
            {"prompt": "x", "ref_engine": "snapref", "reference_2": key},
            {"prompt": "x", "ref_engine": "img2img", "reference": key, "reference_2": key},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                response, worker = self.start(payload)
                self.assertEqual(response.status_code, 422, response.text)
                worker.assert_not_called()

    def test_snapref_settings_are_saved_on_png_and_legacy_defaults(self):
        output = self.root / "output/Anima-Gem"
        output.mkdir(parents=True)
        settings = {
            "prompt": "1girl, cafe",
            "negative": "worst quality",
            "size": "1344x768",
            "seed": 42,
            "steps": 28,
            "cfg": 4.5,
            "upscale": 1,
        }
        name = "studio-0123456789abcdef_00001_.png"
        meta = {
            "gem": {
                "lora": "",
                "weight": 0.65,
                "reference": True,
                "denoise": 1.0,
                "method": "snapref",
                "snap_mode": "style",
                "snap_strength": 0.7,
                "snap_strength_2": 0.4,
                "snap_fidelity": 0.8,
                "snap_two": False,
                "snap_references": 2,
                "settings": settings,
            }
        }
        info = PngImagePlugin.PngInfo()
        info.add_text("gem", json.dumps(meta["gem"]))
        Image.new("RGB", (8, 8), "blue").save(output / name, pnginfo=info)
        with patch("webui.gem_backend.configured", return_value=self.runtime):
            row = self.client.get("/api/gem/settings/" + name).json()
        self.assertEqual(
            (
                row["RefEngine"],
                row["SnapMode"],
                row["SnapStrength"],
                row["SnapStrength2"],
                row["SnapFidelity"],
                row["SnapTwo"],
                row["SnapReferences"],
                row["hadReference"],
            ),
            ("snapref", "style", 0.7, 0.4, 0.8, False, 2, True),
        )
        # Images saved before this feature default to the original VAE redraw.
        old = {"gem": dict(meta["gem"])}
        for key in ("method", "snap_mode", "snap_strength", "snap_strength_2", "snap_fidelity", "snap_two", "snap_references"):
            old["gem"].pop(key)
        old_info = PngImagePlugin.PngInfo()
        old_info.add_text("gem", json.dumps(old["gem"]))
        old_name = "studio-fedcba9876543210_00001_.png"
        Image.new("RGB", (8, 8), "red").save(output / old_name, pnginfo=old_info)
        with patch("webui.gem_backend.configured", return_value=self.runtime):
            row = self.client.get("/api/gem/settings/" + old_name).json()
        self.assertEqual(
            (row["RefEngine"], row["SnapMode"], row["SnapStrength"], row["SnapTwo"]),
            ("img2img", "cs", 1.0, False),
        )

    def test_page_and_script_expose_snapref_controls(self):
        html = self.client.get("/").text
        for token in (
            'id="gemRefEngine"',
            '<option value="snapref" selected>',
            'id="gemSnapMode"',
            '<option value="cs" selected>',
            '<option value="char">',
            '<option value="style">',
            'id="gemSnapStrength" min="0" max="2" step="0.05" value="1.0"',
            'id="gemSnapStrength2" min="0" max="2" step="0.05" value="1.0"',
            'id="gemSnapFidelity" min="0" max="1" step="0.05" value="1.0"',
            'id="gemSnapTwo"',
            'id="gemSnapHint"',
            'id="gemAddRef2"',
            'id="gemFile2"',
            'id="gemRef2Preview"',
            'id="gemRedrawOpts" hidden',
            'id="gemSamplerNote"',
        ):
            self.assertIn(token, html)
        script = self.client.get("/gem.js").text
        for token in (
            "ref_engine:engine",
            "reference_2:ref2",
            "snap_mode:snapMode",
            "snap_strength:Number",
            "snap_strength_2:Number",
            "snap_fidelity:Number",
            "snap_two:engine===",
            "keepReferenceStyle",
            "const snapOn=",
            "updateRefMode",
        ):
            self.assertIn(token, script)


if __name__ == "__main__":
    unittest.main()
