#!/usr/bin/env python3
"""tshirt_upscale.py — deterministic T-shirt print upscaler.

Turns transparent (or opaque) artwork PNGs into clean, halo-free, print-ready
PNGs at an exact DPI (default 300) for DTG/DTF printing:

* alpha-noise cleanup (zeroes faint background residue below a threshold),
* tight crop to the artwork bounding box plus a safety margin,
* premultiplied-alpha Lanczos resampling via ffmpeg (no edge halos),
* exact PNG pHYs DPI metadata written in pure Python,
* optional dark/light QA previews and a JSON report.

Standard library only. Requires ``ffmpeg``; ``ffprobe`` is optional.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import struct
import subprocess
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__version__ = "1.0.0"

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_SUFFIX = "_tshirt_300dpi"
QA_STEM_MARKERS = ("_qa_full", "_qa_edge")
DARK_BG = "0x222222"
LIGHT_BG = "0xe5e5e5"
QA_FULL_MAX_SIDE = 1200
QA_EDGE_SIZE = 1000
UPSCALE_WARN_FACTOR = 3.0

# pix_fmt prefixes (as reported by ffprobe) that carry an alpha channel.
_ALPHA_PIX_FMT_PREFIXES = (
    "rgba", "bgra", "argb", "abgr", "ya", "yuva", "gbrap", "pal8a",
)

EXIT_OK = 0
EXIT_FILE_FAILED = 1
EXIT_USAGE = 2


class ToolError(Exception):
    """A per-file processing failure."""


class FFmpegUnavailable(Exception):
    """ffmpeg is missing or blocked."""


# --------------------------------------------------------------------------
# ffmpeg helpers
# --------------------------------------------------------------------------

def _describe_returncode(rc: int) -> str:
    if rc in (137, -9):
        return (f"exit code {rc} (SIGKILL) — the binary may be blocked by an "
                "OS security policy (e.g. Santa on macOS)")
    return f"exit code {rc}"


def check_ffmpeg(ffmpeg: str) -> str:
    """Return the resolved ffmpeg path or raise FFmpegUnavailable."""
    path = shutil.which(ffmpeg)
    if path is None:
        raise FFmpegUnavailable(
            f"ffmpeg not found ({ffmpeg!r}). Install it (e.g. `brew install "
            "ffmpeg` or `apt install ffmpeg`) or set FFMPEG=/path/to/ffmpeg.")
    try:
        proc = subprocess.run([path, "-version"], capture_output=True,
                              timeout=30)
    except OSError as exc:
        raise FFmpegUnavailable(f"ffmpeg at {path} cannot be executed: {exc}")
    except subprocess.TimeoutExpired:
        raise FFmpegUnavailable(f"ffmpeg at {path} timed out on -version")
    if proc.returncode != 0:
        raise FFmpegUnavailable(
            f"ffmpeg at {path} failed to run: "
            f"{_describe_returncode(proc.returncode)}")
    return path


def run_ffmpeg(ffmpeg: str, args: list[str], *, capture_stdout: bool = False
               ) -> bytes:
    cmd = [ffmpeg, "-nostdin", "-hide_banner", *args]
    try:
        proc = subprocess.run(cmd, capture_output=True, shell=False)
    except OSError as exc:
        raise ToolError(f"cannot execute ffmpeg: {exc}")
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        raise ToolError(f"ffmpeg failed ({_describe_returncode(proc.returncode)})"
                        + (f": {err}" if err else ""))
    return proc.stdout if capture_stdout else b""


# --------------------------------------------------------------------------
# PNG helpers (pure Python)
# --------------------------------------------------------------------------

def iter_png_chunks(data: bytes):
    """Yield (type, payload, raw_chunk_bytes) for every chunk in a PNG."""
    if data[:8] != PNG_SIGNATURE:
        raise ToolError("not a PNG file (bad signature)")
    pos = 8
    n = len(data)
    while pos + 8 <= n:
        (length,) = struct.unpack(">I", data[pos:pos + 4])
        ctype = data[pos + 4:pos + 8]
        end = pos + 12 + length
        if end > n:
            raise ToolError("truncated PNG chunk")
        yield ctype, data[pos + 8:pos + 8 + length], data[pos:end]
        pos = end
        if ctype == b"IEND":
            break


def read_png_header(path: Path) -> dict[str, Any] | None:
    """Parse IHDR (and look for tRNS) without decoding pixels.

    Returns None if the file is not a PNG.
    """
    with open(path, "rb") as fh:
        head = fh.read(8)
        if head != PNG_SIGNATURE:
            return None
        info: dict[str, Any] = {"has_trns": False}
        while True:
            hdr = fh.read(8)
            if len(hdr) < 8:
                break
            length, ctype = struct.unpack(">I4s", hdr)
            if ctype == b"IHDR":
                payload = fh.read(length)
                w, h, depth, ctype_px, _, _, _ = struct.unpack(">IIBBBBB",
                                                               payload[:13])
                info.update(width=w, height=h, bit_depth=depth,
                            color_type=ctype_px)
                fh.seek(4, os.SEEK_CUR)  # CRC
            elif ctype == b"tRNS":
                info["has_trns"] = True
                break
            elif ctype in (b"IDAT", b"IEND"):
                break
            else:
                fh.seek(length + 4, os.SEEK_CUR)
        if "width" not in info:
            raise ToolError("PNG has no IHDR chunk")
        return info


_PNG_COLOR_PIX_FMT = {0: "gray", 2: "rgb24", 3: "pal8", 4: "ya8", 6: "rgba"}


def png_pix_fmt(info: dict[str, Any]) -> str:
    base = _PNG_COLOR_PIX_FMT.get(info["color_type"], "unknown")
    if info["bit_depth"] == 16:
        base = {"gray": "gray16be", "rgb24": "rgb48be", "ya8": "ya16be",
                "rgba": "rgba64be"}.get(base, base)
    return base


def make_phys_chunk(dpi: int) -> bytes:
    ppm = round(dpi / 0.0254)
    data = struct.pack(">IIB", ppm, ppm, 1)
    crc = zlib.crc32(b"pHYs" + data) & 0xFFFFFFFF
    return struct.pack(">I", 9) + b"pHYs" + data + struct.pack(">I", crc)


def set_png_dpi(data: bytes, dpi: int) -> bytes:
    """Return PNG bytes with exactly one pHYs chunk (right after IHDR)."""
    out = [PNG_SIGNATURE]
    seen_ihdr = False
    for ctype, _payload, raw in iter_png_chunks(data):
        if ctype == b"pHYs":
            continue
        out.append(raw)
        if ctype == b"IHDR":
            if seen_ihdr:
                raise ToolError("PNG has multiple IHDR chunks")
            seen_ihdr = True
            out.append(make_phys_chunk(dpi))
    if not seen_ihdr:
        raise ToolError("PNG has no IHDR chunk")
    return b"".join(out)


def read_png_dpi(path: Path) -> tuple[int, int, int] | None:
    """Return (ppu_x, ppu_y, unit) from the pHYs chunk, or None."""
    data = Path(path).read_bytes()
    for ctype, payload, _raw in iter_png_chunks(data):
        if ctype == b"pHYs":
            return struct.unpack(">IIB", payload)
    return None


# --------------------------------------------------------------------------
# Probing
# --------------------------------------------------------------------------

def probe(path: Path, ffmpeg: str, ffprobe: str | None) -> dict[str, Any]:
    png = None
    try:
        png = read_png_header(path)
    except OSError as exc:
        raise ToolError(f"cannot read input: {exc}")

    info: dict[str, Any] | None = None
    if ffprobe:
        try:
            proc = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "v:0",
                 "-show_entries", "stream=width,height,pix_fmt",
                 "-of", "json", str(path)],
                capture_output=True, shell=False, timeout=60)
            if proc.returncode == 0:
                streams = json.loads(proc.stdout or b"{}").get("streams") or []
                if streams and streams[0].get("width"):
                    s = streams[0]
                    info = {"width": int(s["width"]), "height": int(s["height"]),
                            "pix_fmt": s.get("pix_fmt") or "unknown",
                            "probe": "ffprobe"}
        except (OSError, ValueError, subprocess.TimeoutExpired):
            info = None

    if info is None:
        if png is None:
            raise ToolError("cannot probe input: ffprobe unavailable/failed "
                            "and file is not a PNG")
        info = {"width": png["width"], "height": png["height"],
                "pix_fmt": png_pix_fmt(png), "probe": "png-ihdr"}

    if png is not None:
        has_alpha = png["color_type"] in (4, 6) or png["has_trns"]
    else:
        has_alpha = info["pix_fmt"].startswith(_ALPHA_PIX_FMT_PREFIXES)
    info["has_alpha"] = bool(has_alpha)
    return info


# --------------------------------------------------------------------------
# Alpha analysis
# --------------------------------------------------------------------------

def _table(pred) -> bytes:
    return bytes(1 if pred(v) else 0 for v in range(256))


@dataclass
class AlphaAnalysis:
    transparent_0: int
    stray_low: int
    edge_mid: int
    opaque_255: int
    threshold: int
    effectively_opaque: bool
    bbox: tuple[int, int, int, int] | None  # inclusive x0, y0, x1, y1
    soft_band_suspected: bool = False
    stray_contiguous_ratio: float = 0.0
    stray_near_art_ratio: float = 0.0

    def stats_dict(self) -> dict[str, int]:
        return {"transparent_0": self.transparent_0,
                "stray_low": self.stray_low,
                "edge_mid": self.edge_mid,
                "opaque_255": self.opaque_255,
                "threshold": self.threshold}


def extract_alpha(path: Path, ffmpeg: str, w: int, h: int) -> bytes:
    buf = run_ffmpeg(ffmpeg, [
        "-v", "error", "-i", str(path), "-frames:v", "1",
        "-vf", "format=rgba,alphaextract",
        "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_stdout=True)
    if len(buf) != w * h:
        raise ToolError(f"unexpected alpha plane size {len(buf)} "
                        f"(expected {w * h})")
    return buf


def analyze_alpha(buf: bytes, w: int, h: int, threshold: int) -> AlphaAnalysis:
    """Histogram + bounding box of pixels with alpha >= threshold."""
    t = max(threshold, 1)  # alpha 0 is never artwork
    transparent_0 = buf.count(0)
    opaque_255 = buf.count(255)
    if threshold > 1:
        stray_low = buf.translate(
            _table(lambda v: 1 <= v < threshold)).count(1)
    else:
        stray_low = 0
    edge_mid = w * h - transparent_0 - opaque_255 - stray_low
    effectively_opaque = opaque_255 == w * h

    mask = buf.translate(_table(lambda v: v >= t))
    first = mask.find(1)
    if first < 0:
        return AlphaAnalysis(transparent_0, stray_low, edge_mid, opaque_255,
                             threshold, effectively_opaque, None)
    last = mask.rfind(1)
    y0, y1 = first // w, last // w
    x0, x1 = w, -1
    for y in range(y0, y1 + 1):
        start = y * w
        end = start + w
        fx = mask.find(1, start, end)
        if fx < 0:
            continue
        lx = mask.rfind(1, start, end)
        if fx - start < x0:
            x0 = fx - start
        if lx - start > x1:
            x1 = lx - start
    a = AlphaAnalysis(transparent_0, stray_low, edge_mid, opaque_255,
                      threshold, effectively_opaque, (x0, y0, x1, y1))
    if stray_low:
        _assess_soft_band(a, buf, mask, w, h)
    return a


def _assess_soft_band(a: AlphaAnalysis, buf: bytes, art_mask: bytes,
                      w: int, h: int) -> None:
    """Heuristic: is the stray low-alpha content a smooth band (glow/shadow)
    hugging the artwork rather than scattered background-removal noise?

    * contiguity: fraction of stray pixels with a horizontally or vertically
      adjacent non-zero-alpha pixel (bit-parallel via big-int masks),
    * proximity: fraction of stray pixels inside the artwork bbox expanded by
      10 % of the larger image side (min 16 px).
    """
    T = a.threshold
    stray = buf.translate(_table(lambda v: 1 <= v < T))
    nonzero = buf.translate(_table(lambda v: v >= 1))
    s = int.from_bytes(stray, "big")
    nz = int.from_bytes(nonzero, "big")
    row_bits = 8 * w
    neigh = (nz << 8) | (nz >> 8) | (nz << row_bits) | (nz >> row_bits)
    contiguous = (s & neigh).bit_count()
    a.stray_contiguous_ratio = contiguous / a.stray_low

    x0, y0, x1, y1 = a.bbox  # type: ignore[misc]
    pad = max(16, round(0.10 * max(w, h)))
    ex0, ey0 = max(0, x0 - pad), max(0, y0 - pad)
    ex1, ey1 = min(w - 1, x1 + pad), min(h - 1, y1 + pad)
    near = 0
    for y in range(ey0, ey1 + 1):
        base = y * w
        near += stray.count(1, base + ex0, base + ex1 + 1)
    a.stray_near_art_ratio = near / a.stray_low

    min_count = max(50, (w * h) // 20000)
    a.soft_band_suspected = (a.stray_low >= min_count
                             and a.stray_contiguous_ratio >= 0.9
                             and a.stray_near_art_ratio >= 0.9)


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def compute_crop(bbox: tuple[int, int, int, int] | None, src_w: int,
                 src_h: int, margin: int, no_crop: bool
                 ) -> tuple[int, int, int, int]:
    """Return (crop_x, crop_y, crop_w, crop_h)."""
    if no_crop or bbox is None:
        return 0, 0, src_w, src_h
    x0, y0, x1, y1 = bbox
    cx = max(0, x0 - margin)
    cy = max(0, y0 - margin)
    cx1 = min(src_w - 1, x1 + margin)
    cy1 = min(src_h - 1, y1 + margin)
    return cx, cy, cx1 - cx + 1, cy1 - cy + 1


def compute_target(crop_w: int, crop_h: int, width_inches: float, dpi: int,
                   max_height_inches: float | None) -> tuple[int, int]:
    target_w = round(width_inches * dpi)
    raw_h = crop_h * target_w / crop_w
    target_h = max(2, int(round(raw_h / 2.0)) * 2)
    if max_height_inches is not None:
        max_h = round(max_height_inches * dpi)
        if target_h > max_h:
            target_h = max_h
            raw_w = crop_w * target_h / crop_h
            target_w = max(2, int(round(raw_w / 2.0)) * 2)
    return target_w, target_h


# --------------------------------------------------------------------------
# Filtergraphs
# --------------------------------------------------------------------------

SCALE_FLAGS = "lanczos+accurate_rnd+full_chroma_int"


def build_rgba_filter(crop: tuple[int, int, int, int] | None, threshold: int,
                      target: tuple[int, int] | None) -> str:
    parts: list[str] = []
    if crop is not None:
        cx, cy, cw, ch = crop
        parts.append(f"crop={cw}:{ch}:{cx}:{cy}")
    # Normalise to 8-bit RGBA first so the threshold is in 8-bit units even
    # for 16-bit / palette inputs.
    parts.append("format=rgba")
    if threshold > 0:
        parts.append(f"lutrgb=a='if(lt(val\\,{threshold})\\,0\\,val)'")
    parts.append("premultiply=inplace=1")
    if target is not None:
        tw, th = target
        parts.append(f"scale={tw}:{th}:flags={SCALE_FLAGS}")
    parts.append("unpremultiply=inplace=1")
    parts.append("format=rgba")
    return ",".join(parts)


def build_rgb_filter(target: tuple[int, int] | None) -> str:
    parts: list[str] = []
    if target is not None:
        tw, th = target
        parts.append(f"scale={tw}:{th}:flags={SCALE_FLAGS}")
    parts.append("format=rgb24")
    return ",".join(parts)


# --------------------------------------------------------------------------
# QA previews
# --------------------------------------------------------------------------

def find_edge_point(alpha: bytes, w: int, h: int) -> tuple[int, int]:
    """Pick a transparent→opaque boundary near the vertical/horizontal centre."""
    cy = h // 2
    # Search rows outward from the centre for the first left-side transition.
    for dy in range(0, h):
        for y in (cy - dy, cy + dy):
            if 0 <= y < h:
                row = alpha[y * w:(y + 1) * w]
                if row and row[0] < 128:
                    for x in range(w):
                        if row[x] >= 128:
                            return x, y
        if dy > h // 2:
            break
    cx = w // 2
    for y in range(h):
        if alpha[y * w + cx] >= 128:
            return cx, y
    return w // 2, h // 2


def make_qa_previews(ffmpeg: str, output: Path, out_w: int, out_h: int,
                     qa_dir: Path, stem: str, has_alpha: bool) -> list[str]:
    qa_dir.mkdir(parents=True, exist_ok=True)
    full_path = qa_dir / f"{stem}_qa_full.png"
    edge_path = qa_dir / f"{stem}_qa_edge.png"

    scale = min(1.0, QA_FULL_MAX_SIDE / max(out_w, out_h))
    pw = max(2, int(round(out_w * scale / 2)) * 2)
    ph = max(2, int(round(out_h * scale / 2)) * 2)
    graph = (
        f"color=c={DARK_BG}:s={pw}x{ph}[dark];"
        f"color=c={LIGHT_BG}:s={pw}x{ph}[light];"
        f"[0:v]format=rgba,premultiply=inplace=1,"
        f"scale={pw}:{ph}:flags={SCALE_FLAGS},unpremultiply=inplace=1,"
        f"format=rgba,split[a][b];"
        f"[dark][a]overlay=0:0:format=auto:shortest=1,format=rgb24[d];"
        f"[light][b]overlay=0:0:format=auto:shortest=1,format=rgb24[l];"
        f"[d][l]hstack=inputs=2"
    )
    run_ffmpeg(ffmpeg, ["-y", "-v", "error", "-i", str(output),
                        "-filter_complex", graph, "-frames:v", "1",
                        "-update", "1", str(full_path)])

    cw, ch = min(QA_EDGE_SIZE, out_w), min(QA_EDGE_SIZE, out_h)
    if has_alpha:
        alpha = extract_alpha(output, ffmpeg, out_w, out_h)
        ex, ey = find_edge_point(alpha, out_w, out_h)
    else:
        ex, ey = out_w // 2, out_h // 2
    cx = min(max(0, ex - cw // 2), out_w - cw)
    cy = min(max(0, ey - ch // 2), out_h - ch)
    graph = (
        f"color=c={DARK_BG}:s={cw}x{ch}[bg];"
        f"[0:v]crop={cw}:{ch}:{cx}:{cy},format=rgba[fg];"
        f"[bg][fg]overlay=0:0:format=auto:shortest=1,format=rgb24"
    )
    run_ffmpeg(ffmpeg, ["-y", "-v", "error", "-i", str(output),
                        "-filter_complex", graph, "-frames:v", "1",
                        "-update", "1", str(edge_path)])
    return [str(full_path.resolve()), str(edge_path.resolve())]


# --------------------------------------------------------------------------
# Input discovery
# --------------------------------------------------------------------------

def is_generated_name(path: Path, suffix: str) -> bool:
    stem = path.stem
    return stem.endswith(suffix) or any(m in stem for m in QA_STEM_MARKERS)


def discover_inputs(inputs: list[str], recursive: bool, pattern: str,
                    suffix: str) -> tuple[list[Path], list[dict[str, Any]]]:
    """Return (files_to_process, results_for_missing_or_ignored_inputs)."""
    files: list[Path] = []
    errors: list[dict[str, Any]] = []
    seen: set[Path] = set()

    def add(p: Path) -> None:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            files.append(p)

    for raw in inputs:
        p = Path(raw).expanduser()
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            for child in sorted(it):
                if (child.is_file() and fnmatch.fnmatchcase(child.name, pattern)
                        and not child.name.startswith(".tmp_")
                        and not is_generated_name(child, suffix)):
                    add(child)
        elif p.is_file():
            if is_generated_name(p, suffix):
                errors.append({"input": str(p.resolve()), "output": None,
                               "status": "skipped",
                               "warnings": ["Input looks like a generated "
                                            "output (suffix/QA name); "
                                            "ignored"]})
            else:
                add(p)
        else:
            errors.append({"input": str(p), "output": None, "status": "failed",
                           "error": "input not found", "warnings": []})
    return files, errors


# --------------------------------------------------------------------------
# Per-file processing
# --------------------------------------------------------------------------

@dataclass
class Options:
    width_inches: float = 12.0
    max_height_inches: float | None = None
    dpi: int = 300
    alpha_threshold: int = 8
    margin_px: int = 8
    no_crop: bool = False
    suffix: str = DEFAULT_SUFFIX
    output_dir: Path | None = None
    skip_existing: bool = False
    overwrite: bool = False
    allow_downscale: bool = True
    qa_preview: Path | None = None
    qa_preview_enabled: bool = False
    dry_run: bool = False


@dataclass
class Result:
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> str:
        return self.data.get("status", "failed")


def output_path_for(src: Path, opts: Options) -> Path:
    out_dir = opts.output_dir if opts.output_dir is not None else src.parent
    return out_dir / f"{src.stem}{opts.suffix}.png"


def process_file(src: Path, opts: Options, ffmpeg: str,
                 ffprobe: str | None) -> dict[str, Any]:
    out_path = output_path_for(src, opts)
    res: dict[str, Any] = {"input": str(src.resolve()),
                           "output": str(out_path.resolve()),
                           "status": "pending", "warnings": []}
    warnings: list[str] = res["warnings"]

    if out_path.exists() and not opts.dry_run:
        if opts.skip_existing:
            res["status"] = "skipped"
            warnings.append("Output already exists (--skip-existing)")
            return res
        if not opts.overwrite:
            res["status"] = "failed"
            res["error"] = ("output already exists; pass --overwrite or "
                            "--skip-existing")
            return res
    elif out_path.exists() and opts.dry_run:
        warnings.append("Output already exists" + (
            "; would be skipped" if opts.skip_existing else
            "; would be overwritten" if opts.overwrite else
            "; would fail without --overwrite/--skip-existing"))

    info = probe(src, ffmpeg, ffprobe)
    src_w, src_h = info["width"], info["height"]
    res["source"] = {"width": src_w, "height": src_h,
                     "pix_fmt": info["pix_fmt"], "has_alpha": info["has_alpha"],
                     "effectively_opaque": False}

    use_alpha = info["has_alpha"]
    bbox = None
    if use_alpha:
        buf = extract_alpha(src, ffmpeg, src_w, src_h)
        an = analyze_alpha(buf, src_w, src_h, opts.alpha_threshold)
        del buf
        res["alpha_stats"] = an.stats_dict()
        if an.effectively_opaque:
            res["source"]["effectively_opaque"] = True
            warnings.append("Image has an alpha channel but no transparent "
                            "pixels; skipping alpha crop/cleanup")
            use_alpha = False
        elif an.bbox is None:
            raise ToolError(
                f"image is fully transparent (no pixel with alpha >= "
                f"{max(opts.alpha_threshold, 1)}); nothing to print")
        else:
            bbox = an.bbox
            res["artwork_bbox"] = {"x0": bbox[0], "y0": bbox[1],
                                   "x1": bbox[2], "y1": bbox[3]}
            if an.soft_band_suspected:
                warnings.append(
                    f"{an.stray_low} low-alpha pixels (1..{opts.alpha_threshold - 1}) "
                    "form a smooth band around the artwork — this may be an "
                    "intentional glow/drop shadow; consider --alpha-threshold 0")
    else:
        res["alpha_stats"] = None

    if use_alpha:
        cx, cy, cw, ch = compute_crop(bbox, src_w, src_h, opts.margin_px,
                                      opts.no_crop)
    else:
        cx, cy, cw, ch = 0, 0, src_w, src_h
    res["crop"] = {"x": cx, "y": cy, "width": cw, "height": ch,
                   "margin_px": 0 if (opts.no_crop or not use_alpha)
                   else opts.margin_px}

    tw, th = compute_target(cw, ch, opts.width_inches, opts.dpi,
                            opts.max_height_inches)
    scale_factor = tw / cw
    target: tuple[int, int] | None = (tw, th)
    if scale_factor < 1.0:
        if opts.allow_downscale:
            warnings.append(f"Info: downscaling by {scale_factor:.2f}x "
                            "(source exceeds target size)")
        else:
            warnings.append("Info: source exceeds target size; keeping native "
                            "resolution (--no-allow-downscale)")
            tw, th, scale_factor, target = cw, ch, 1.0, None
    if scale_factor > UPSCALE_WARN_FACTOR:
        warnings.append(
            f"Upscale factor {scale_factor:.2f}x exceeds 3.0x; Lanczos may "
            "soften fine detail — consider AI super-resolution (e.g. "
            "Real-ESRGAN) before resizing.")

    print_w_in = tw / opts.dpi
    print_h_in = th / opts.dpi
    res["output_info"] = {
        "width": tw, "height": th, "dpi": opts.dpi,
        "print_width_in": round(print_w_in, 2),
        "print_height_in": round(print_h_in, 2),
        "print_width_cm": round(print_w_in * 2.54, 2),
        "print_height_cm": round(print_h_in * 2.54, 2),
        "scale_factor": round(scale_factor, 2),
        "file_size_bytes": None,
    }
    res["qa_previews"] = []

    if use_alpha:
        is_crop = not (cx == 0 and cy == 0 and cw == src_w and ch == src_h)
        vf = build_rgba_filter((cx, cy, cw, ch) if is_crop else None,
                               opts.alpha_threshold, target)
    else:
        vf = build_rgb_filter(target)
    res["filtergraph"] = vf

    if opts.dry_run:
        res["status"] = "dry-run"
        return res

    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".tmp_{src.stem}_{os.getpid()}.png"
    try:
        run_ffmpeg(ffmpeg, ["-y", "-v", "error", "-i", str(src), "-vf", vf,
                            "-frames:v", "1", "-update", "1", str(tmp)])
        data = set_png_dpi(tmp.read_bytes(), opts.dpi)
        tmp.write_bytes(data)
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    res["output_info"]["file_size_bytes"] = out_path.stat().st_size

    if opts.qa_preview_enabled:
        qa_dir = opts.qa_preview if opts.qa_preview is not None else out_dir
        res["qa_previews"] = make_qa_previews(
            ffmpeg, out_path, tw, th, qa_dir, out_path.stem, use_alpha)

    res["status"] = "processed"
    return res


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def _fmt_size(n: int | None) -> str:
    if n is None:
        return "-"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024  # type: ignore[assignment]
    return str(n)


def print_human(results: list[dict[str, Any]], stream=sys.stdout) -> None:
    for r in results:
        name = Path(r["input"]).name
        status = r["status"]
        print(f"[{status}] {name}", file=stream)
        if r.get("output") and status in ("processed", "dry-run", "skipped"):
            print(f"    output : {r['output']}", file=stream)
        if r.get("error"):
            print(f"    error  : {r['error']}", file=stream)
        src = r.get("source")
        if src:
            print(f"    source : {src['width']}x{src['height']} "
                  f"{src['pix_fmt']} alpha={src['has_alpha']}", file=stream)
        bb = r.get("artwork_bbox")
        if bb:
            print(f"    artwork: x {bb['x0']}..{bb['x1']}, "
                  f"y {bb['y0']}..{bb['y1']}", file=stream)
        st = r.get("alpha_stats")
        if st:
            print(f"    alpha  : {st['stray_low']} stray px (<{st['threshold']}) "
                  "removed", file=stream)
        c = r.get("crop")
        if c:
            print(f"    crop   : {c['width']}x{c['height']} at "
                  f"({c['x']},{c['y']})", file=stream)
        o = r.get("output_info")
        if o:
            print(f"    output : {o['width']}x{o['height']} px, "
                  f"{o['scale_factor']:.2f}x, "
                  f"{o['print_width_in']:.2f}\" x {o['print_height_in']:.2f}\" "
                  f"({o['print_width_cm']:.1f} x {o['print_height_cm']:.1f} cm) "
                  f"@ {o['dpi']} DPI, {_fmt_size(o['file_size_bytes'])}",
                  file=stream)
        for q in r.get("qa_previews") or []:
            print(f"    qa     : {q}", file=stream)
        for w in r.get("warnings") or []:
            print(f"    warn   : {w}", file=stream)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

_QA_DEFAULT = object()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tshirt_upscale.py",
        description="Crop, clean and upscale artwork PNGs into 300 DPI "
                    "print-ready PNGs for DTG/DTF T-shirt printing.")
    p.add_argument("inputs", nargs="+", metavar="INPUT",
                   help="image files or directories")
    p.add_argument("-w", "--width-inches", type=float, default=12.0,
                   help="target print width in inches (default 12.0)")
    p.add_argument("--max-height-inches", type=float, default=None,
                   help="optional max print height in inches "
                        "(16.0 recommended for DTG)")
    p.add_argument("--dpi", type=int, default=300,
                   help="target resolution (default 300)")
    p.add_argument("--alpha-threshold", type=int, default=8,
                   help="zero alpha values below this (default 8; 0 disables)")
    p.add_argument("--margin-px", type=int, default=8,
                   help="transparent margin around artwork, source px "
                        "(default 8)")
    p.add_argument("--no-crop", action="store_true",
                   help="keep the original canvas instead of cropping")
    p.add_argument("--suffix", default=DEFAULT_SUFFIX,
                   help=f"output stem suffix (default {DEFAULT_SUFFIX})")
    p.add_argument("-o", "--output-dir", type=Path, default=None,
                   help="output directory (default: next to each input)")
    p.add_argument("--skip-existing", action="store_true",
                   help="skip inputs whose output already exists")
    p.add_argument("--overwrite", action="store_true",
                   help="overwrite existing outputs")
    p.add_argument("--allow-downscale", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="scale down when the source exceeds the target "
                        "(default on; --no-allow-downscale keeps native size)")
    p.add_argument("--qa-preview", nargs="?", const=_QA_DEFAULT, default=None,
                   metavar="DIR",
                   help="write dark/light QA previews (to DIR, or next to "
                        "the output)")
    p.add_argument("--dry-run", action="store_true",
                   help="analyse only; write nothing")
    p.add_argument("--json", action="store_true",
                   help="emit a JSON report on stdout")
    p.add_argument("-r", "--recursive", action="store_true",
                   help="recurse into directories")
    p.add_argument("--glob", default="*.[pP][nN][gG]",
                   help="filename pattern for directory scans "
                        "(default *.[pP][nN][gG])")
    p.add_argument("--version", action="version",
                   version=f"%(prog)s {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    errs = []
    if args.width_inches <= 0:
        errs.append("--width-inches must be > 0")
    if args.max_height_inches is not None and args.max_height_inches <= 0:
        errs.append("--max-height-inches must be > 0")
    if args.dpi <= 0:
        errs.append("--dpi must be > 0")
    if not 0 <= args.alpha_threshold <= 255:
        errs.append("--alpha-threshold must be in 0..255")
    if args.margin_px < 0:
        errs.append("--margin-px must be >= 0")
    if args.skip_existing and args.overwrite:
        errs.append("--skip-existing and --overwrite are mutually exclusive")
    if not args.suffix:
        errs.append("--suffix must not be empty")
    if errs:
        for e in errs:
            parser.print_usage(sys.stderr)
            print(f"{parser.prog}: error: {e}", file=sys.stderr)
        return EXIT_USAGE

    try:
        ffmpeg = check_ffmpeg(os.environ.get("FFMPEG", "ffmpeg"))
    except FFmpegUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    ffprobe = shutil.which(os.environ.get("FFPROBE", "ffprobe"))

    qa_enabled = args.qa_preview is not None
    qa_dir = (None if args.qa_preview in (None, _QA_DEFAULT)
              else Path(args.qa_preview).expanduser())

    opts = Options(
        width_inches=args.width_inches,
        max_height_inches=args.max_height_inches,
        dpi=args.dpi,
        alpha_threshold=args.alpha_threshold,
        margin_px=args.margin_px,
        no_crop=args.no_crop,
        suffix=args.suffix,
        output_dir=args.output_dir.expanduser() if args.output_dir else None,
        skip_existing=args.skip_existing,
        overwrite=args.overwrite,
        allow_downscale=args.allow_downscale,
        qa_preview=qa_dir,
        qa_preview_enabled=qa_enabled,
        dry_run=args.dry_run,
    )

    files, results = discover_inputs(args.inputs, args.recursive, args.glob,
                                     args.suffix)
    for f in files:
        try:
            results.append(process_file(f, opts, ffmpeg, ffprobe))
        except ToolError as exc:
            results.append({"input": str(f.resolve()),
                            "output": str(output_path_for(f, opts).resolve()),
                            "status": "failed", "error": str(exc),
                            "warnings": []})
        except OSError as exc:
            results.append({"input": str(f.resolve()),
                            "output": str(output_path_for(f, opts).resolve()),
                            "status": "failed", "error": f"I/O error: {exc}",
                            "warnings": []})

    if not results:
        print("warning: no input images found", file=sys.stderr)

    if args.json:
        json.dump(results, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print_human(results)

    return EXIT_FILE_FAILED if any(r["status"] == "failed" for r in results) \
        else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
