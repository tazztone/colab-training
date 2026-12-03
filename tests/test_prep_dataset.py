import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import prep_dataset  # noqa: E402


class TestPrepDataset(unittest.TestCase):
    def test_zip_flatten_junk_strip_and_sidecar_preserve(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            zpath = root / "chars.zip"
            out = root / "dataset"

            img_tmp = root / "a.png"
            Image.new("RGB", (600, 600), (120, 80, 40)).save(img_tmp)

            with zipfile.ZipFile(zpath, "w") as zf:
                zf.write(img_tmp, arcname="nested_folder/portrait.png")
                zf.writestr("nested_folder/portrait.txt", "[trigger], smiling outdoors")
                zf.writestr("__MACOSX/nested_folder/._portrait.png", b"junk")
                zf.writestr("nested_folder/.DS_Store", b"junk")

            res = prep_dataset.sanitize_dataset(zpath, out)
            self.assertEqual(len(res["kept"]), 1)
            self.assertTrue((out / "portrait.png").is_file())
            self.assertEqual(
                (out / "portrait.txt").read_text(encoding="utf-8").strip(),
                "[trigger], smiling outdoors",
            )

    def test_exif_orientation_transposed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            src.mkdir()

            im = Image.new("RGB", (600, 800), (50, 100, 150))
            exif = im.getexif()
            exif[274] = 6  # 90 degrees CW -> transposed should be 800x600
            im.save(src / "rot.jpg", format="JPEG", exif=exif.tobytes())

            prep_dataset.sanitize_dataset(src, out)
            with Image.open(out / "rot.jpg") as fixed:
                self.assertEqual(fixed.size, (800, 600))

    def test_stem_collision_and_small_image_filter(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "src"
            out = root / "out"
            out_allow = root / "out_allow"
            src.mkdir()

            Image.new("RGB", (600, 600), (10, 20, 30)).save(src / "dup.jpg")
            Image.new("RGB", (600, 600), (40, 50, 60)).save(src / "dup.png")
            Image.new("RGB", (300, 300), (70, 80, 90)).save(src / "tiny.png")

            res = prep_dataset.sanitize_dataset(src, out)
            self.assertEqual(len(res["kept"]), 2)
            self.assertEqual(len(res["skipped_small"]), 1)
            stems = sorted(p.stem for p in res["kept"])
            self.assertEqual(stems, ["dup", "dup_1"])

            res_allow = prep_dataset.sanitize_dataset(src, out_allow, allow_small=True)
            self.assertEqual(len(res_allow["kept"]), 3)

    def test_captioner_skips_existing_and_enforces_trigger(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td)
            Image.new("RGB", (600, 600)).save(ds / "keep.png")
            (ds / "keep.txt").write_text("[trigger], manual caption\n", encoding="utf-8")
            Image.new("RGB", (600, 600)).save(ds / "gen.png")

            calls: list[str] = []

            def mock_cap(p: Path) -> str:
                calls.append(p.name)
                return "standing in a sunlit park wearing a blue coat"

            written = prep_dataset.caption_dataset(ds, mock_cap)
            self.assertEqual(calls, ["gen.png"])
            self.assertEqual([p.name for p in written], ["gen.txt"])
            self.assertEqual(
                (ds / "gen.txt").read_text(encoding="utf-8").strip(),
                "[trigger], standing in a sunlit park wearing a blue coat",
            )
            self.assertEqual(
                (ds / "keep.txt").read_text(encoding="utf-8").strip(),
                "[trigger], manual caption",
            )

    def test_mask_qa_flagging_contact_sheet_and_drive_mirror(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds = root / "ds"
            masks = root / "masks"
            preview = root / "mask_preview.jpg"
            drive_cache = root / "drive_cache"
            ds.mkdir()

            Image.new("RGB", (512, 512), (255, 0, 0)).save(ds / "sparse.png")
            Image.new("RGB", (512, 512), (0, 255, 0)).save(ds / "good.png")
            Image.new("RGB", (512, 512), (0, 0, 255)).save(ds / "full.png")
            (ds / "good.txt").write_text("[trigger], test\n", encoding="utf-8")

            def mock_mask(img: Image.Image) -> Image.Image:
                r, g, b = img.getpixel((0, 0))
                m = Image.new("L", img.size, 0)
                if r > 200:
                    # ~4% coverage -> flagged sparse
                    m.paste(255, (0, 0, 100, 100))
                elif g > 200:
                    # 50% coverage -> OK
                    m.paste(255, (0, 0, 256, 512))
                else:
                    # 100% coverage -> flagged too large
                    m.paste(255, (0, 0, 512, 512))
                return m

            reports = prep_dataset.generate_masks(
                ds, masks, mock_mask, feather_radius=0.0, preview_path=preview
            )
            by_name = {r.image_path.name: r for r in reports}
            self.assertTrue(by_name["sparse.png"].flagged)
            self.assertFalse(by_name["good.png"].flagged)
            self.assertTrue(by_name["full.png"].flagged)
            self.assertTrue(preview.is_file())

            copied = prep_dataset.mirror_prep_to_drive(
                ds, drive_cache, mask_dir=masks, preview_path=preview
            )
            self.assertTrue((drive_cache / "captions" / "good.txt").is_file())
            self.assertTrue((drive_cache / "masks" / "good.png").is_file())
            self.assertTrue((drive_cache / "mask_preview.jpg").is_file())
            self.assertEqual(len(copied), 5)

    def test_openrouter_captioner_builds_payload_and_parses_response(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td)
            Image.new("RGB", (1400, 1200), (120, 140, 160)).save(ds / "shot.png")

            captured = {}

            class FakeResp:
                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return json.dumps(
                        {
                            "choices": [
                                {
                                    "message": {
                                        "content": "candid outdoor portrait wearing a dark jacket"
                                    }
                                }
                            ]
                        }
                    ).encode("utf-8")

            def fake_urlopen(req, timeout=60.0):
                captured["url"] = req.full_url
                captured["auth"] = req.get_header("Authorization")
                captured["body"] = json.loads(req.data.decode("utf-8"))
                return FakeResp()

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                fn = prep_dataset.make_openrouter_captioner(
                    "test-key", model="google/gemini-2.5-flash"
                )
                written = prep_dataset.caption_dataset(ds, fn)

            self.assertEqual(len(written), 1)
            self.assertEqual(captured["url"], "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(captured["auth"], "Bearer test-key")
            self.assertEqual(captured["body"]["model"], "google/gemini-2.5-flash")
            img_part = captured["body"]["messages"][1]["content"][1]
            self.assertTrue(
                img_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
            )
            self.assertEqual(
                (ds / "shot.txt").read_text(encoding="utf-8").strip(),
                "[trigger], candid outdoor portrait wearing a dark jacket",
            )


if __name__ == "__main__":
    unittest.main()
