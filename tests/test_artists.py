import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from webui.app import AppState, create_app
from webui.artists import artist_tags, load_artists, normalize_artists


class ArtistLogicTests(unittest.TestCase):
    def test_catalog_is_clean(self):
        artists = load_artists()
        self.assertGreaterEqual(len(artists), 400)
        tags = [item["tag"] for item in artists]
        self.assertIn("@ebifurya", tags)
        self.assertIn("@hammer (sunset beach)", tags)
        for item in artists:
            self.assertTrue(item["name"])
            self.assertTrue(item["tag"].startswith("@"))
            self.assertEqual(item["tag"], item["tag"].lower())
            self.assertNotIn("_", item["tag"])
            self.assertNotIn("  ", item["tag"])
            self.assertGreaterEqual(item["posts"], 0)
        self.assertEqual(len(tags), len(set(tags)))

    def test_normalize_artists(self):
        cases = {
            "": "",
            "1girl, solo, @Mika_Pikazo, smile": "1girl, solo, @mika pikazo, smile",
            "1girl, (@Hammer_(Sunset_Beach):1.2), smile": "1girl, (@hammer (sunset beach):1.2), smile",
            "1girl, @hammer (sunset beach), 1girl": "1girl, @hammer (sunset beach), 1girl",
            "1girl, (@wlop:0.8), night": "1girl, (@wlop:0.8), night",
            "write to a@b.com please": "write to a@b.com please",
            "no artist tag, 1girl": "no artist tag, 1girl",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_artists(raw), expected)

    def test_artist_tags(self):
        self.assertEqual(artist_tags("1girl, solo"), [])
        self.assertEqual(
            artist_tags("1girl, @Mika_Pikazo, (@wlop:0.8), @mika_pikazo, smile"),
            [{"tag": "@mika pikazo", "weight": 1.0}, {"tag": "@wlop", "weight": 0.8}],
        )
        self.assertEqual(
            artist_tags("1girl, @hammer_(sunset_beach), (@ebifurya:1.2)"),
            [
                {"tag": "@hammer (sunset beach)", "weight": 1.0},
                {"tag": "@ebifurya", "weight": 1.2},
            ],
        )

    def test_spaced_known_name_and_weight(self):
        self.assertEqual(
            artist_tags("1girl, @mikage takashi, smile"),
            [{"tag": "@mikage takashi", "weight": 1.0}],
        )
        self.assertEqual(
            artist_tags("1girl, (@mikage takashi:1.2), smile"),
            [{"tag": "@mikage takashi", "weight": 1.2}],
        )
        self.assertEqual(
            artist_tags("1girl, (@hammer (sunset beach):0.8)"),
            [{"tag": "@hammer (sunset beach)", "weight": 0.8}],
        )


class ArtistApiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = TestClient(create_app(self.root))
        self.addCleanup(self.client.close)

    def test_artists_endpoint(self):
        response = self.client.get("/api/gem/artists")
        self.assertEqual(response.status_code, 200)
        artists = response.json()["artists"]
        self.assertGreaterEqual(len(artists), 400)
        self.assertEqual(artists[0]["tag"], "@ebifurya")
        for item in artists[:20]:
            self.assertEqual(set(item), {"name", "tag", "posts"})

    def test_start_accepts_artist_tags(self):
        with (
            patch("webui.gem_backend.configured", return_value={"comfy": str(self.root)}),
            patch.object(AppState, "run_worker") as worker,
        ):
            response = self.client.post(
                "/api/gem/start",
                json={"prompt": "1girl, @Ebifurya, (@hammer_(sunset_beach):1.2)"},
            )
            self.assertEqual(response.status_code, 200, response.text)
            worker.assert_called_once()

    def test_start_artist_only_prompt(self):
        # 只有 @ 标签时不是空白提示词。
        with (
            patch("webui.gem_backend.configured", return_value={"comfy": str(self.root)}),
            patch.object(AppState, "run_worker") as worker,
        ):
            response = self.client.post("/api/gem/start", json={"prompt": "@Ebifurya"})
            self.assertEqual(response.status_code, 200, response.text)
            worker.assert_called_once()

    def test_page_has_artist_controls(self):
        html = self.client.get("/").text
        for token in (
            'id="gemArtistBtn"',
            'id="gemArtistPanel"',
            'id="gemArtistMenu"',
            'id="gemArtistChips"',
            'id="gemArtistSearch"',
            'id="gemArtistList"',
            'id="gemArtistNote"',
        ):
            self.assertIn(token, html)
        script = self.client.get("/gem.js").text
        self.assertIn("/api/gem/artists", script)
        self.assertIn("normalizeArtistTag", script)


if __name__ == "__main__":
    unittest.main()
