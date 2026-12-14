"""Test suite for tshirt_upscale.py (spec §2.5).

Standard library only; runs with `python -m unittest` or `pytest`.
Synthetic PNGs are written in pure Python; outputs are decoded with ffmpeg.
"""

from __future__ import annotations

import io
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from contextlib import redirect_stdout
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import tshirt_upscale as tu  # noqa: E402

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = unittest.skipUnless(FFMPEG, "ffmpeg not installed")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _chunk(ctype: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + ctype + data
            + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF))


def write_png(path: Path, w: int, h: int, pixels, color_type: int = 6) -> Path:
    """pixels(x, y) -> tuple of channels (4 for RGBA, 3 for RGB)."""
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(pixels(x, y))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    path.write_bytes(tu.PNG_SIGNATURE + _chunk(b"IHDR", ihdr)
                     + _chunk(b"IDAT", zlib.compress(bytes(raw), 6))
                     + _chunk(b"IEND", b""))
    return path


def decode_rgba(path: Path) -> tuple[int, int, bytes]:
    info = tu.read_png_header(path)
    w, h = info["width"], info["height"]
    data = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(path), "-f", "rawvideo",
         "-pix_fmt", "rgba", "-"], capture_output=True, check=True).stdout
    assert len(data) == w * h * 4
    return w, h, data


def px(data: bytes, w: int, x: int, y: int) -> tuple[int, int, int, int]:
    i = (y * w + x) * 4
    return tuple(data[i:i + 4])  # type: ignore[return-value]


def run_cli(*args: str) -> tuple[int, list[dict]]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        code = tu.main([*args, "--json"])
    return code, json.loads(buf.getvalue())


def square_with_noise(x: int, y: int):
    if 150 <= x < 350 and 150 <= y < 350:
        return (255, 220, 0, 255)
    # scattered alpha=2 residue near the corners
    if (x < 40 or x > 460) and (y < 40 or y > 460) and (x * 7 + y * 13) % 5 == 0:
        return (182, 175, 161, 2)
    return (182, 175, 161, 0)


# --------------------------------------------------------------------------
# unit tests (no ffmpeg)
# --------------------------------------------------------------------------

class GeometryTests(unittest.TestCase):
    def test_target_default_width(self):
        self.assertEqual(tu.compute_target(1000, 1000, 12.0, 300, None),
                         (3600, 3600))

    def test_target_even_height(self):
        tw, th = tu.compute_target(1558, 1702, 12.0, 300, None)
        self.assertEqual(tw, 3600)
        self.assertEqual(th % 2, 0)
        self.assertEqual(th, 3932)

    def test_max_height_cap(self):
        self.assertEqual(tu.compute_target(400, 1000, 12.0, 300, 16.0),
                         (1920, 4800))

    def test_crop_clamped(self):
        self.assertEqual(tu.compute_crop((2, 3, 97, 98), 100, 100, 8, False),
                         (0, 0, 100, 100))

    def test_no_crop(self):
        self.assertEqual(tu.compute_crop((10, 10, 20, 20), 50, 60, 8, True),
                         (0, 0, 50, 60))


class AlphaAnalysisTests(unittest.TestCase):
    def test_histogram_and_bbox(self):
        w, h = 10, 6
        buf = bytearray(w * h)
        buf[0] = 3                     # stray
        buf[2 * w + 4] = 255
        buf[3 * w + 6] = 100           # edge
        a = tu.analyze_alpha(bytes(buf), w, h, 8)
        self.assertEqual(a.stray_low, 1)
        self.assertEqual(a.edge_mid, 1)
        self.assertEqual(a.opaque_255, 1)
        self.assertEqual(a.transparent_0, w * h - 3)
        self.assertEqual(a.bbox, (4, 2, 6, 3))
        self.assertFalse(a.effectively_opaque)

    def test_fully_opaque(self):
        a = tu.analyze_alpha(b"\xff" * 20, 5, 4, 8)
        self.assertTrue(a.effectively_opaque)

    def test_fully_transparent(self):
        a = tu.analyze_alpha(b"\x05" * 20, 5, 4, 8)
        self.assertIsNone(a.bbox)

    def test_glow_band_detected(self):
        # 100x100: opaque square 40..59 surrounded by a continuous 1..7 ramp
        w = h = 100
        buf = bytearray(w * h)
        for y in range(h):
            for x in range(w):
                d = max(abs(x - 49.5), abs(y - 49.5))
                if d < 10:
                    buf[y * w + x] = 255
                elif d < 17:
                    buf[y * w + x] = max(1, 7 - int(d - 10))
        a = tu.analyze_alpha(bytes(buf), w, h, 8)
        self.assertTrue(a.soft_band_suspected)

    def test_scattered_noise_not_glow(self):
        w = h = 200
        buf = bytearray(w * h)
        for y in range(90, 110):
            buf[y * w + 90:y * w + 110] = b"\xff" * 20
        for i in range(0, w * h, 37):
            if buf[i] == 0:
                buf[i] = 2
        a = tu.analyze_alpha(bytes(buf), w, h, 8)
        self.assertFalse(a.soft_band_suspected)


class PhysChunkTests(unittest.TestCase):
    def test_replace_existing_phys(self):
        with tempfile.TemporaryDirectory() as d:
            p = write_png(Path(d) / "x.png", 2, 2, lambda x, y: (1, 2, 3, 4))
            data = p.read_bytes()
            # insert a bogus 72 DPI pHYs after IHDR
            ihdr_end = 8 + 25
            bogus = _chunk(b"pHYs", struct.pack(">IIB", 2835, 2835, 1))
            data = data[:ihdr_end] + bogus + data[ihdr_end:]
            out = tu.set_png_dpi(data, 300)
            chunks = [c for c, _, _ in tu.iter_png_chunks(out)]
            self.assertEqual(chunks, [b"IHDR", b"pHYs", b"IDAT", b"IEND"])


class DiscoveryTests(unittest.TestCase):
    def test_ignores_generated_names(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ("a.png", "B.PNG", "a_tshirt_300dpi.png",
                      "a_tshirt_300dpi_qa_full.png", "c.jpg", ".tmp_a_1.png"):
                (Path(d) / n).write_bytes(b"")
            files, _ = tu.discover_inputs([d], False, "*.[pP][nN][gG]",
                                          tu.DEFAULT_SUFFIX)
            self.assertEqual(sorted(f.name for f in files), ["B.PNG", "a.png"])


# --------------------------------------------------------------------------
# end-to-end tests (ffmpeg)
# --------------------------------------------------------------------------

@needs_ffmpeg
class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    # §2.5.1
    def test_alpha_noise_cleanup_and_tight_crop(self):
        src = write_png(self.dir / "sq.png", 500, 500, square_with_noise)
        code, res = run_cli(str(src), "--margin-px", "8", "-w", "2")
        self.assertEqual(code, 0)
        r = res[0]
        self.assertEqual(r["status"], "processed")
        self.assertEqual((r["crop"]["x"], r["crop"]["y"], r["crop"]["width"],
                          r["crop"]["height"]), (142, 142, 216, 216))
        self.assertGreater(r["alpha_stats"]["stray_low"], 0)
        w, h, data = decode_rgba(Path(r["output"]))
        self.assertEqual((w, h), (600, 600))
        for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            self.assertEqual(px(data, w, x, y)[3], 0)
        self.assertEqual(px(data, w, w // 2, h // 2), (255, 220, 0, 255))

    def test_noise_far_from_art_is_zeroed_without_crop(self):
        src = write_png(self.dir / "sq.png", 500, 500, square_with_noise)
        code, res = run_cli(str(src), "--no-crop", "-w", "500", "--dpi", "1")
        self.assertEqual(code, 0)
        w, h, data = decode_rgba(Path(res[0]["output"]))
        self.assertEqual((w, h), (500, 500))
        alphas = data[3::4]
        noise_alpha = [alphas[y * w + x] for y in range(40) for x in range(40)]
        self.assertEqual(max(noise_alpha), 0)

    # §2.5.2
    def test_no_gray_halo(self):
        for hidden in ((0, 0, 0), (128, 128, 128)):
            with self.subTest(hidden=hidden):
                def pix(x, y, hidden=hidden):
                    if 20 <= x < 44 and 20 <= y < 44:
                        return (255, 220, 0, 255)
                    return (*hidden, 0)
                src = write_png(self.dir / f"h{hidden[0]}.png", 64, 64, pix)
                code, res = run_cli(str(src), "-w", "640", "--dpi", "1",
                                    "--no-crop", "--overwrite")
                self.assertEqual(code, 0)
                w, h, data = decode_rgba(Path(res[0]["output"]))
                checked = 0
                for i in range(0, len(data), 4):
                    r, g, b, a = data[i:i + 4]
                    if 32 <= a <= 224:
                        checked += 1
                        # colour must stay yellow, not drift toward gray/black
                        self.assertGreaterEqual(r, 235, (r, g, b, a))
                        self.assertGreaterEqual(g, 195, (r, g, b, a))
                        self.assertLessEqual(b, 25, (r, g, b, a))
                self.assertGreater(checked, 0)

    # §2.5.3
    def test_white_on_transparent_preserved(self):
        def pix(x, y):
            if 30 <= x < 70 and 10 <= y < 90:
                return (255, 255, 255, 255)
            return (0, 0, 0, 0)
        src = write_png(self.dir / "white.png", 100, 100, pix)
        code, res = run_cli(str(src), "--margin-px", "4", "-w", "48",
                            "--dpi", "1")
        self.assertEqual(code, 0)
        r = res[0]
        self.assertEqual(r["artwork_bbox"],
                         {"x0": 30, "y0": 10, "x1": 69, "y1": 89})
        self.assertEqual((r["crop"]["x"], r["crop"]["y"], r["crop"]["width"],
                          r["crop"]["height"]), (26, 6, 48, 88))
        w, h, data = decode_rgba(Path(r["output"]))
        self.assertEqual(px(data, w, w // 2, h // 2), (255, 255, 255, 255))

    # §2.5.4
    def test_opaque_rgb(self):
        src = write_png(self.dir / "rgb.png", 80, 60,
                        lambda x, y: (x * 3, y * 4, 100), color_type=2)
        code, res = run_cli(str(src), "-w", "1")
        self.assertEqual(code, 0)
        r = res[0]
        self.assertFalse(r["source"]["has_alpha"])
        out = Path(r["output"])
        info = tu.read_png_header(out)
        self.assertEqual(info["color_type"], 2)
        self.assertEqual(info["bit_depth"], 8)
        self.assertEqual((info["width"], info["height"]), (300, 224))
        self.assertEqual(tu.read_png_dpi(out), (11811, 11811, 1))

    def test_effectively_opaque_rgba(self):
        src = write_png(self.dir / "full.png", 40, 40,
                        lambda x, y: (10, 20, 30, 255))
        code, res = run_cli(str(src), "-w", "1")
        self.assertEqual(code, 0)
        r = res[0]
        self.assertTrue(r["source"]["effectively_opaque"])
        self.assertTrue(any("no transparent pixels" in w for w in r["warnings"]))
        self.assertEqual(tu.read_png_header(Path(r["output"]))["color_type"], 2)

    def test_fully_transparent_fails(self):
        src = write_png(self.dir / "empty.png", 20, 20,
                        lambda x, y: (255, 255, 255, 3))
        code, res = run_cli(str(src))
        self.assertEqual(code, 1)
        self.assertEqual(res[0]["status"], "failed")
        self.assertFalse((self.dir / "empty_tshirt_300dpi.png").exists())

    # §2.5.5
    def test_phys_chunk_integrity(self):
        src = write_png(self.dir / "sq.png", 500, 500, square_with_noise)
        code, res = run_cli(str(src), "-w", "1")
        self.assertEqual(code, 0)
        data = Path(res[0]["output"]).read_bytes()
        chunks = list(tu.iter_png_chunks(data))
        self.assertEqual(chunks[0][0], b"IHDR")
        self.assertEqual(chunks[1][0], b"pHYs")
        phys = [c for c in chunks if c[0] == b"pHYs"]
        self.assertEqual(len(phys), 1)
        _, payload, raw = phys[0]
        self.assertEqual(struct.unpack(">IIB", payload), (11811, 11811, 1))
        (crc,) = struct.unpack(">I", raw[-4:])
        self.assertEqual(crc, zlib.crc32(b"pHYs" + payload) & 0xFFFFFFFF)
        # every chunk CRC valid
        for ctype, payload, raw in chunks:
            (crc,) = struct.unpack(">I", raw[-4:])
            self.assertEqual(crc, zlib.crc32(ctype + payload) & 0xFFFFFFFF)

    # §2.5.6
    def test_max_height_cap(self):
        src = write_png(self.dir / "tall.png", 400, 1000,
                        lambda x, y: (200, 50, 50, 255), color_type=6)
        code, res = run_cli(str(src), "--width-inches", "12",
                            "--max-height-inches", "16", "--dpi", "300",
                            "--dry-run")
        self.assertEqual(code, 0)
        o = res[0]["output_info"]
        self.assertEqual((o["width"], o["height"]), (1920, 4800))
        self.assertFalse((self.dir / "tall_tshirt_300dpi.png").exists())

    # §2.5.7
    def test_idempotent_batch(self):
        sq = lambda x, y: (1, 2, 3, 255) if 2 <= x < 8 and 2 <= y < 8 else (0, 0, 0, 0)  # noqa: E731
        write_png(self.dir / "a.png", 10, 10, sq)
        write_png(self.dir / "b.png", 10, 10, sq)
        existing = write_png(self.dir / "a_tshirt_300dpi.png", 10, 10, sq)
        before = existing.read_bytes()
        code, res = run_cli(str(self.dir), "--skip-existing", "-w", "0.1")
        self.assertEqual(code, 0)
        by_name = {Path(r["input"]).name: r["status"] for r in res}
        self.assertEqual(by_name, {"a.png": "skipped", "b.png": "processed"})
        self.assertEqual(existing.read_bytes(), before)
        self.assertFalse(
            (self.dir / "a_tshirt_300dpi_tshirt_300dpi.png").exists())
        names = sorted(p.name for p in self.dir.iterdir())
        self.assertEqual(names, ["a.png", "a_tshirt_300dpi.png", "b.png",
                                 "b_tshirt_300dpi.png"])

    def test_collision_without_overwrite_fails(self):
        src = write_png(self.dir / "a.png", 10, 10,
                        lambda x, y: (1, 2, 3, 255))
        self.assertEqual(run_cli(str(src), "-w", "0.1")[0], 0)
        code, res = run_cli(str(src), "-w", "0.1")
        self.assertEqual(code, 1)
        self.assertIn("--overwrite", res[0]["error"])
        self.assertEqual(run_cli(str(src), "-w", "0.1", "--overwrite")[0], 0)

    def test_qa_previews_and_paths_with_spaces(self):
        sub = self.dir / "my art (v2)"
        sub.mkdir()
        src = write_png(sub / "logo 1.png", 500, 500, square_with_noise)
        qa = self.dir / "qa dir"
        code, res = run_cli(str(src), "-w", "4", "--qa-preview", str(qa))
        self.assertEqual(code, 0)
        previews = res[0]["qa_previews"]
        self.assertEqual(len(previews), 2)
        full = tu.read_png_header(Path(previews[0]))
        self.assertEqual(full["width"], 2 * 1200)
        edge = tu.read_png_header(Path(previews[1]))
        self.assertEqual((edge["width"], edge["height"]), (1000, 1000))
        # edge preview composited over #222222: top-left is background
        _, _, data = decode_rgba(Path(previews[1]))
        self.assertEqual(px(data, 1000, 0, 0), (0x22, 0x22, 0x22, 255))

    def test_no_allow_downscale_keeps_native(self):
        src = write_png(self.dir / "big.png", 120, 80,
                        lambda x, y: (9, 9, 9, 255), color_type=6)
        code, res = run_cli(str(src), "-w", "0.1", "--no-allow-downscale")
        self.assertEqual(code, 0)
        o = res[0]["output_info"]
        self.assertEqual((o["width"], o["height"]), (120, 80))

    def test_upscale_warning(self):
        src = write_png(self.dir / "tiny.png", 20, 20,
                        lambda x, y: (9, 9, 9, 255))
        _, res = run_cli(str(src), "--dry-run")
        self.assertTrue(any("exceeds 3.0x" in w for w in res[0]["warnings"]))

    def test_sixteen_bit_and_palette_inputs(self):
        src16 = self.dir / "deep.png"
        subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                        "color=c=red@0.5:s=32x32,format=rgba64be",
                        "-frames:v", "1", str(src16)], check=True)
        srcpal = self.dir / "pal.png"
        subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i",
                        "color=c=blue:s=32x32,format=pal8",
                        "-frames:v", "1", str(srcpal)], check=True)
        code, res = run_cli(str(src16), str(srcpal), "-w", "0.5")
        self.assertEqual(code, 0, res)
        for r in res:
            info = tu.read_png_header(Path(r["output"]))
            self.assertEqual(info["bit_depth"], 8)

    def test_missing_input_and_bad_args(self):
        code, res = run_cli(str(self.dir / "nope.png"))
        self.assertEqual(code, 1)
        with redirect_stdout(io.StringIO()):
            import contextlib
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(tu.main(["x.png", "--overwrite",
                                          "--skip-existing"]), 2)


class FFmpegMissingTests(unittest.TestCase):
    def test_missing_ffmpeg_exit_2(self):
        import contextlib
        import os
        old = os.environ.get("FFMPEG")
        os.environ["FFMPEG"] = "/nonexistent/ffmpeg"
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(tu.main(["x.png"]), 2)
        finally:
            if old is None:
                del os.environ["FFMPEG"]
            else:
                os.environ["FFMPEG"] = old


if __name__ == "__main__":
    unittest.main()
