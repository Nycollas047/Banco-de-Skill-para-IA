import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import preview  # noqa: E402


@unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow não instalado")
class PreviewTest(unittest.TestCase):
    def test_bars_scale_and_crop(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            shot, out = Path(folder, "shot.png"), Path(folder, "deck.png")
            Image.new("RGB", (1920, 1080), (255, 255, 255)).save(shot)
            preview.main([str(shot), "--to", "steam-deck-lcd", "--out", str(out)])
            with Image.open(out) as image:
                self.assertEqual(image.size, (1280, 800))
                self.assertEqual(image.getpixel((640, 39)), (0, 0, 0))
                self.assertEqual(image.getpixel((640, 40)), (255, 255, 255))
            preview.main([str(shot), "--to", "steam-deck-lcd", "--out", str(out),
                          "--crop", "0", "0", "300", "150", "--zoom", "2"])
            with Image.open(out) as image:
                self.assertEqual(image.size, (400, 200))
                self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))

    def test_refuses_overwrite_and_bad_crop(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            shot = Path(folder, "shot.png")
            Image.new("RGB", (100, 100)).save(shot)
            with self.assertRaises(SystemExit):
                preview.main([str(shot), "--to", "steam-deck-lcd", "--out", str(shot)])
            with self.assertRaises(SystemExit):
                preview.main([str(shot), "--to", "steam-deck-lcd", "--out", str(Path(folder, "a.png")),
                              "--crop", "90", "0", "20", "10"])


if __name__ == "__main__":
    unittest.main()
