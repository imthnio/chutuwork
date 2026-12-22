import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from webui import shared_models as shared


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        tree = tempfile.TemporaryDirectory()
        self.addCleanup(tree.cleanup)
        self.root = Path(tree.name)
        self.pool = self.root / "provider/pool"
        self.pool.mkdir(parents=True)
        self.target = self.root / "instance/krea2"

    def test_fresh_download_requires_matching_contents(self):
        part = self.root / "model.safetensors.part"
        header = json.dumps({"weight": {"data_offsets": [0, 3]}}).encode()
        data = len(header).to_bytes(8, "little") + header + b"abc"
        self.assertEqual(set(shared.DOWNLOAD_SHA256), set(shared.SIZES))
        with (
            patch.dict(shared.SIZES, {shared.RAW: (len(data),)}),
            patch.dict(shared.DOWNLOAD_SHA256, {shared.RAW: hashlib.sha256(data).hexdigest()}),
        ):
            part.write_bytes(data)
            self.assertTrue(shared.verified_download(part, shared.RAW))
            part.write_bytes(data[:-1] + b"d")
            self.assertFalse(shared.verified_download(part, shared.RAW))
        part.write_bytes(b'{"tokenizer_class":"wrong"}')
        self.assertFalse(shared.verified_download(part, "tokenizer_config.json"))

    def test_fp8_raw_and_turbo_cannot_be_interchanged(self):
        name = "krea2_raw_fp8_scaled.safetensors"
        path = self.pool / name
        header = json.dumps({"attn": {"data_offsets": [0, 3]}}).encode()
        path.write_bytes(len(header).to_bytes(8, "little") + header + b"abc")
        self.assertNotEqual(shared.FIRST_TENSOR[name], shared.FIRST_TENSOR[name.replace("raw", "turbo")])
        with patch.dict(shared.SIZES, {name: (path.stat().st_size,)}):
            self.assertFalse(shared.matches(path, name))
            with patch.dict(shared.FIRST_TENSOR, {name: hashlib.sha256(b"abc").hexdigest()}):
                self.assertTrue(shared.matches(path, name))

    @patch("webui.shared_models.shutil.disk_usage")
    def test_space_accounts_for_sparse_parts(self, usage):
        path = self.root / "model.part"
        with path.open("wb") as stream:
            stream.truncate(1024**2)
        expected = shared.SIZES[shared.RAW][0]
        usage.return_value.free = expected - path.stat().st_blocks * 512 - 1
        self.assertFalse(shared.space_available(path, shared.RAW))
        usage.return_value.free += 1
        self.assertTrue(shared.space_available(path, shared.RAW))

    def test_unknown_mount(self):
        result = set(
            shared.mount_roots(
                [
                    r"1 0 0:1 / /vendor/Model\040Library ro,nosuid - fuse demo ro",
                    "2 1 0:2 / /vendor/custom ro - nfs provider ro",
                    "3 2 0:3 / /volume rw - nfs provider rw",
                    "4 3 0:4 / /proc/xyz ro - proc proc ro",
                    "5 4 0:5 / / ro - ext4 root ro",
                ]
            )
        )
        self.assertIn(Path("/vendor/Model Library"), result)
        self.assertIn(Path("/vendor/custom"), result)
        self.assertIn(Path("/volume/models"), result)
        self.assertNotIn(Path("/proc/xyz"), result)
        self.assertNotIn(Path("/"), result)

    def test_missing_and_partial(self):
        self.assertEqual(shared.link_krea(self.target, [self.pool]), 0)
        src = self.pool / "some-provider/Krea-2-Raw/raw.safetensors"
        src.parent.mkdir(parents=True)
        header = json.dumps({"weight": {"data_offsets": [0, 3]}}).encode()
        src.write_bytes(len(header).to_bytes(8, "little") + header + b"abc")
        self.assertFalse(shared.matches(src, shared.RAW))
        with (
            patch.dict(shared.SIZES, {shared.RAW: (src.stat().st_size,)}),
            patch.dict(
                shared.FIRST_TENSOR, {shared.RAW: hashlib.sha256(b"abc").hexdigest()}
            ),
        ):
            self.assertEqual(shared.link_krea(self.target, [self.pool]), 1)
            self.assertTrue((self.target / shared.RAW).samefile(src))
            self.assertFalse((self.target / shared.TEXT).exists())
            self.assertEqual(shared.link_krea(self.target, [self.pool]), 0)
            (self.target / shared.RAW).unlink()
            (self.target / shared.RAW).write_bytes(b"keep")
            self.assertEqual(shared.link_krea(self.target, [self.pool]), 0)
            self.assertEqual((self.target / shared.RAW).read_bytes(), b"keep")

    def test_krea_vae_comfy_and_diffusers_layouts(self):
        for name, key in (
            ("qwen_image_vae.safetensors", "decoder.conv1.weight"),
            ("diffusion_pytorch_model.safetensors", "decoder.conv_in.weight"),
        ):
            src = self.pool / name
            for channels in (8, 16):
                with self.subTest(name=name, channels=channels):
                    tensor = {"shape": [384, channels, 3, 3, 3], "data_offsets": [0, 3]}
                    header = json.dumps({key: tensor}).encode()
                    src.write_bytes(len(header).to_bytes(8, "little") + header + b"abc")
                    with patch.dict(shared.SIZES, {shared.VAE: (src.stat().st_size,)}):
                        self.assertEqual(shared.matches(src, shared.VAE), channels == 16)

    def test_explicit_and_no_recursive_links(self):
        folder = self.pool / "shared/split_files/text_encoders"
        folder.mkdir(parents=True)
        asset = folder / "qwen_3_06b_base.safetensors"
        asset.touch()
        (folder / "loop").symlink_to(self.pool)
        with patch.dict("os.environ", {"KREA2_MODEL_ROOTS": str(self.pool)}):
            self.assertEqual(next(shared.find_files([asset.name])), asset)
        self.assertEqual(list(shared.find_files([asset.name], [self.pool])), [asset])
