# Specification: Deterministic T-Shirt Print Upscaler (`tshirt-upscale`) + Companion AI Skill

> **Audience:** Another AI coding harness or developer implementing a deterministic Python CLI tool and an optional companion agent skill (`SKILL.md`).
>
> **Goal:** Turn transparent (or opaque) artwork PNGs into clean, halo-free, **300 DPI** print-ready PNGs sized for DTG/DTF T-shirt printing using `ffmpeg` Lanczos resampling, automated alpha-noise cleanup, tight cropping, and exact PNG DPI metadata—with zero third-party Python dependencies.

---

## 1. Architecture Split: Deterministic Script vs. Companion Skill

Not every step of T-shirt print prep should be hardcoded, and not every step should rely on an LLM. Split responsibilities cleanly:

| Layer | Owns |
| :--- | :--- |
| **Deterministic Python CLI (`tshirt_upscale.py`)** | Probing metadata, computing alpha histograms & exact content bounding boxes, cleaning stray low-alpha background residue, premultiplied-alpha Lanczos scaling via `ffmpeg`, writing exact PNG `pHYs` 300 DPI metadata, batch discovery (`--skip-existing`), generating dark/light QA preview images, and emitting structured JSON/table reports. |
| **Companion AI Skill (`tshirt-print-prep/SKILL.md`)** | Visually inspecting the artwork and QA previews on **both dark and light backgrounds** (to spot white-on-transparent text, soft shadows/glows vs. dirty background-removal noise, or edge halos), confirming print placement/width with the user, deciding when an upscale factor is too large for Lanczos and should escalate to AI super-resolution (e.g., Real-ESRGAN), and handling opaque-background inputs. |

---

## 2. Deterministic Python Script Specification

### 2.1 Runtime & Dependencies

- **Language:** Python 3.10+ (standard library **only**—no `Pillow`, `numpy`, or `pip` installs required).
- **External binaries:** `ffmpeg` (required) and `ffprobe` (optional; fall back to pure-Python PNG `IHDR` parsing if `ffprobe` is missing or blocked, e.g., by corporate allowlisting such as Santa on macOS).
- **Platforms:** macOS and Linux. Do **not** depend on macOS-only `sips` for DPI tagging (write the PNG `pHYs` chunk directly in Python—see §2.5).

### 2.2 CLI Interface

```text
tshirt_upscale.py [OPTIONS] INPUT [INPUT ...]
```

#### Positional Arguments
- `INPUT`: One or more image file paths or directories.
  - When a directory is given, scan it (non-recursively by default, or recursively with `--recursive`) for matching images (default extensions: `.png`, case-insensitive).
  - Always ignore files whose stem already ends with the configured `--suffix` (default `_tshirt_300dpi`) so batch runs never re-process their own outputs.

#### Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-w`, `--width-inches FLOAT` | `12.0` | Target print width in inches at `--dpi` (e.g., `12.0` → `3600 px` at 300 DPI; `10.0` → `3000 px`). |
| `--max-height-inches FLOAT` | `None` (recommend `16.0` for DTG) | Optional maximum print height in inches. If proportional height exceeds this cap, scale to fit within `(width, max_height)` while preserving aspect ratio. |
| `--dpi INT` | `300` | Target print resolution in DPI (used for both pixel math and PNG `pHYs` chunk). |
| `--alpha-threshold INT` | `8` | Alpha values strictly below this threshold (`0 < a < T`) are zeroed out before scaling and excluded from bounding-box calculation. Set `0` to disable noise removal. |
| `--margin-px INT` | `8` | Transparent safety margin (in **source** pixels) added around each side of the detected artwork bounding box, clamped to image bounds. Prevents anti-aliased edges from touching the canvas border. |
| `--no-crop` | `False` | Keep the original canvas dimensions/aspect ratio instead of tightly cropping to artwork bounds. |
| `--suffix STR` | `_tshirt_300dpi` | Suffix appended to output filename stem (always writes `.png`). |
| `-o`, `--output-dir PATH` | Same dir as each input | Directory for output files. |
| `--skip-existing` | `False` | Skip inputs whose output file already exists (ideal for batch catch-up runs). |
| `--overwrite` | `False` | Overwrite existing output files (default behavior if neither `--skip-existing` nor `--overwrite` is passed: fail/warn on collision, or make `--overwrite` explicit). |
| `--allow-downscale` | `True` | Allow scaling down if cropped source width already exceeds target pixel width. If `False`, keep native resolution and only crop/clean/tag DPI. |
| `--qa-preview [DIR]` | Disabled | Generate dark (`#222222`) and light (`#e5e5e5`) composite QA previews (both full-frame thumbnail and 1:1 zoomed edge crop) for visual verification. |
| `--dry-run` | `False` | Run probing and alpha/bbox analysis without writing output PNGs; print planned crop, target size, scale factor, and warnings. |
| `--json` | `False` | Emit machine-readable JSON report to stdout (for agent harnesses / skills). |
| `-r`, `--recursive` | `False` | Recurse into subdirectories when an `INPUT` is a directory. |
| `--glob PATTERN` | `*.[pP][nN][gG]` | Filename glob filter when scanning directories. |

---

### 2.3 Processing Pipeline (Exact Algorithm)

For each resolved input image:

#### Step 1: Probe Input Metadata
1. Check `ffmpeg` is executable at startup (fail fast with clear message if missing or killed by OS security policy, e.g., exit code 137 / SIGKILL).
2. Read input dimensions `(src_w, src_h)`, pixel format (`pix_fmt`), and whether an alpha channel exists:
   - Prefer `ffprobe -v error -show_entries stream=width,height,pix_fmt -of json <input>`.
   - If `ffprobe` fails or is unavailable, parse PNG `IHDR` directly (width, height, bit depth, color type `6` = RGBA, `4` = gray+alpha, `2` = RGB, `3` = indexed).
3. Determine `has_alpha`:
   - `pix_fmt` contains `a` (e.g., `rgba`, `rgba64be`, `ya8`, `pal8` with `tRNS`), OR PNG color type is `4`/`6` (or `3` with `tRNS` chunk).

#### Step 2: Fast Alpha Extraction, Histogram & Bounding Box (RGBA inputs)
Do **not** implement slow pure-Python PNG zlib/unfiltering for pixel scanning. Instead, extract the raw 8-bit alpha plane directly via `ffmpeg`:

```bash
ffmpeg -v error -i <input> -vf "format=rgba,alphaextract" -f rawvideo -pix_fmt gray -
```

This produces exactly `src_w * src_h` bytes (~0.15s for a 2048×2048 PNG) and handles any bit depth or palette transparency uniformly.

From the raw alpha buffer `buf`:
1. Compute histogram buckets for reporting and diagnostics:
   - `transparent_0`: count of `a == 0`
   - `stray_low`: count of `1 <= a < alpha_threshold`
   - `edge_mid`: count of `alpha_threshold <= a <= 254`
   - `opaque_255`: count of `a == 255`
2. Detect effectively opaque images:
   - If `transparent_0 == 0` and `stray_low == 0` and `edge_mid == 0` (all pixels `255`), mark `effectively_opaque = True`, emit warning `"Image has an alpha channel but no transparent pixels; skipping alpha crop/cleanup"`, and treat as opaque RGB in Step 4.
3. Detect empty/fully-transparent images:
   - If no pixel has `a >= alpha_threshold`, fail for this file with a clear error (do not emit an empty crop).
4. Compute tight bounding box `(x0, y0, x1, y1)` (inclusive) of all pixels with `a >= alpha_threshold`:
   - Scan rows `y = 0 .. src_h - 1` using fast `bytes` / `memoryview` slicing (`row = buf[y*src_w : (y+1)*src_w]`).
   - Quick skip: if `max(row) < alpha_threshold`, skip row (in CPython, `max(bytes_slice)` runs in C and is very fast!).
   - Otherwise find first and last `x` where `row[x] >= alpha_threshold`.
5. Compute crop rectangle (unless `--no-crop`):
   ```python
   crop_x = max(0, x0 - margin_px)
   crop_y = max(0, y0 - margin_px)
   crop_x1 = min(src_w - 1, x1 + margin_px)
   crop_y1 = min(src_h - 1, y1 + margin_px)
   crop_w = crop_x1 - crop_x + 1
   crop_h = crop_y1 - crop_y + 1
   ```
   (If `--no-crop`, use `crop_x=0, crop_y=0, crop_w=src_w, crop_h=src_h`.)

> **Why `--alpha-threshold 8` matters for T-shirts:** AI image generators and background removers frequently leave thousands of faint residue pixels (`alpha = 1..7`) across the "transparent" background. DTG/DTF printers often lay down white underbase ink anywhere `alpha > 0`, producing a visible milky haze on colored or dark garments. Zeroing `alpha < 8` eliminates this noise without harming smooth anti-aliased artwork edges.

#### Step 3: Target Dimension Calculation & Guardrails
```python
target_w = round(width_inches * dpi)
# Preserve aspect ratio, rounded to nearest even integer (matching ffmpeg scale=-2)
raw_h = crop_h * target_w / crop_w
target_h = max(2, int(round(raw_h / 2.0)) * 2)

if max_height_inches is not None:
    max_h = round(max_height_inches * dpi)
    if target_h > max_h:
        target_h = max_h
        raw_w = crop_w * target_h / crop_h
        target_w = max(2, int(round(raw_w / 2.0)) * 2)
```

Compute `scale_factor = target_w / crop_w`:
- Emit a warning in the report if `scale_factor > 3.0`:
  `"Upscale factor {scale_factor:.2f}x exceeds 3.0x; Lanczos may soften fine detail — consider AI super-resolution (e.g. Real-ESRGAN) before resizing."`
- Emit an info note if `scale_factor < 1.0` (downscaling).
- Compute physical print dimensions at `--dpi`:
  - `print_w_in = target_w / dpi`, `print_h_in = target_h / dpi`
  - `print_w_cm = print_w_in * 2.54`, `print_h_cm = print_h_in * 2.54`

#### Step 4: Upscaling via `ffmpeg` (Premultiplied Alpha)

> **Critical Engineering Detail — Premultiplied Alpha:**
> Transparent pixels (`alpha == 0`) in PNGs exported by generators/editors frequently retain hidden non-black RGB values (e.g., `(182, 175, 161, 0)`). Running `scale=...:flags=lanczos` directly on straight-alpha RGBA blends those hidden RGB values into semi-transparent edge pixels, creating a muddy gray or dark halo around the artwork on shirts.
>
> Always run `premultiply=inplace=1` **before** `scale` and `unpremultiply=inplace=1` **after** `scale`!

**RGBA filtergraph** (when `has_alpha` and not `effectively_opaque`):
```text
crop={crop_w}:{crop_h}:{crop_x}:{crop_y},lutrgb=a='if(lt(val\,{T})\,0\,val)',format=rgba,premultiply=inplace=1,scale={target_w}:{target_h}:flags=lanczos+accurate_rnd+full_chroma_int,unpremultiply=inplace=1,format=rgba
```
*(Omit the `lutrgb=...` filter if `--alpha-threshold 0`; omit `crop=...` if `--no-crop`.)*
*(Note the escaped commas `\,` inside the `lutrgb` expression so `ffmpeg` does not parse them as filter separators.)*

**Opaque RGB filtergraph** (when no alpha or `effectively_opaque`):
```text
scale={target_w}:{target_h}:flags=lanczos+accurate_rnd+full_chroma_int,format=rgb24
```

**Exact `ffmpeg` invocation:**
```bash
ffmpeg -y -v error -i <input> -vf "<filtergraph>" -frames:v 1 -update 1 <temp_output.png>
```

Write to a temporary file in the target output directory (e.g., `.tmp_<stem>_<pid>.png`) so partial failures never corrupt an existing file, then apply Step 5 and atomically `os.replace()` to the final path.

#### Step 5: Exact PNG `pHYs` DPI Metadata (Pure Python)

`ffmpeg` does not write a `300 DPI` PNG `pHYs` chunk, and macOS `sips -s dpiWidth 300 -s dpiHeight 300` re-encodes the entire PNG (often inflating file size by 15–25%).

Instead, inject/replace the `pHYs` chunk directly in pure Python (`struct` + `zlib.crc32`):
1. Compute pixels per meter:
   ```python
   ppm = round(dpi / 0.0254)  # 300 DPI -> 11811 px/m
   phys_data = struct.pack(">IIB", ppm, ppm, 1)  # unit=1 (meters)
   phys_chunk = struct.pack(">I", 9) + b"pHYs" + phys_data + struct.pack(">I", zlib.crc32(b"pHYs" + phys_data) & 0xFFFFFFFF)
   ```
2. Parse the PNG chunk stream from `<temp_output.png>`:
   - Verify 8-byte PNG signature (`\x89PNG\r\n\x1a\n`).
   - Copy `IHDR` chunk first.
   - Immediately write `phys_chunk`.
   - Copy all remaining chunks verbatim, **skipping** any pre-existing `pHYs` chunk.
3. Atomically replace `<final_output.png>` with the updated file.

Verify that macOS `sips -g dpiWidth -g dpiHeight` and `ffprobe` report `300.000` DPI / `[SAR 11811:11811]` for the resulting file.

#### Step 6: Optional QA Previews (`--qa-preview`)

When `--qa-preview [DIR]` is specified, generate two verification images per processed file (without modifying the print-ready output):
1. **Full composite (`<stem>_qa_full.png`):** Downscaled side-by-side preview of the output composited over dark charcoal (`#222222`, simulating a dark/black shirt) and light gray (`#e5e5e5`, simulating a white/light shirt). This immediately exposes white-ink elements invisible on white viewers and any uncleaned background residue.
2. **1:1 edge-detail crop (`<stem>_qa_edge.png`):** A `1000 × 1000` (clamped to output dimensions) **unscaled 1:1** crop centered on a high-contrast artwork boundary (e.g., first row/column transition from transparent to opaque near vertical center) composited over `#222222` to check for haloing, ringing, or softness.

#### Step 7: Output Reporting & Exit Codes

- **Human-readable output (default):** Compact summary table showing input, output path, original artwork bounds, stray-alpha pixels removed, output pixel size, upscale factor, print size (inches & cm at DPI), file size, and any warnings.
- **JSON output (`--json`):** Array of per-file result objects:
  ```json
  {
    "input": "/path/to/IMG_7556.PNG",
    "output": "/path/to/IMG_7556_tshirt_300dpi.png",
    "status": "processed",
    "source": { "width": 2048, "height": 2048, "pix_fmt": "rgba", "has_alpha": true },
    "alpha_stats": {
      "transparent_0": 2206669,
      "stray_low": 76646,
      "edge_mid": 11466,
      "opaque_255": 1899523,
      "threshold": 8
    },
    "crop": { "x": 245, "y": 197, "width": 1558, "height": 1702, "margin_px": 8 },
    "output_info": {
      "width": 3600,
      "height": 3932,
      "dpi": 300,
      "print_width_in": 12.0,
      "print_height_in": 13.11,
      "scale_factor": 2.31,
      "file_size_bytes": 9705472
    },
    "qa_previews": [],
    "warnings": []
  }
  ```
- **Exit codes:**
  - `0`: All files succeeded (or skipped via `--skip-existing`).
  - `1`: One or more files failed (continue processing remaining files in a batch, then exit `1`).
  - `2`: Invalid CLI arguments or missing/blocked `ffmpeg`.

---

### 2.4 Edge Cases to Handle Explicitly

1. **Already-upscaled files in batch mode:** Running `tshirt_upscale.py --skip-existing ~/Downloads` must ignore `*_tshirt_300dpi.png` (and any `*_qa_*.png`) as inputs so it never produces `*_tshirt_300dpi_tshirt_300dpi.png`.
2. **White-ink artwork on transparent background:** Never threshold by pixel brightness/luminance—ONLY use the alpha channel for cropping and cleanup. Solid white pixels (`RGB=(255,255,255), A=255`) are real artwork meant for dark shirts.
3. **Soft drop shadows / outer glows:** Warn if `stray_low` (`1 <= a < T`) is unusually concentrated in a smooth band rather than scattered, or allow the caller to pass `--alpha-threshold 0` when soft fades are intentional.
4. **Tall portrait artwork:** Recommend `--max-height-inches 16.0` for standard adult front DTG print zones (`12" × 16"` = `3600 × 4800 px` at 300 DPI) so tall designs don't exceed printer platen height.
5. **16-bit RGBA or indexed palette PNGs:** `ffmpeg`'s `format=rgba` normalizes them cleanly to 8-bit RGBA for DTG/DTF print upload compatibility (most print shops expect 8-bit sRGB PNG).
6. **Spaces or special characters in file paths:** Always pass `ffmpeg`/`ffprobe` arguments as a `list[str]` via `subprocess.run(..., shell=False)`—never shell-interpolate paths.

---

### 2.5 Test Plan for the Implementing Harness

The harness creating `tshirt_upscale.py` should include an automated test suite (`pytest` or `unittest`) that generates synthetic PNGs with `ffmpeg` or pure Python and verifies:

1. **Alpha-noise cleanup & tight crop:** Synthetic `500 × 500` RGBA with a `200 × 200` yellow square centered at `(150, 150)` plus scattered `alpha=2` noise at corners → verify cropped bbox is `(142, 142, 216, 216)` with `--margin-px 8`, and output corners have `alpha == 0`.
2. **No gray edge halo (premultiplied alpha test):** Synthetic RGBA where transparent background pixels have hidden `RGB=(0,0,0), A=0` or `RGB=(128,128,128), A=0` next to bright yellow `RGB=(255,220,0), A=255` → verify semi-transparent edge pixels after upscaling do not darken toward gray/black.
3. **White-on-transparent preservation:** Synthetic RGBA containing solid white `(255,255,255,255)` shape → verify it is included in crop bounds and preserved intact.
4. **Opaque RGB handling:** Synthetic opaque RGB PNG (`color_type=2`) → verify it upscales without failing on `premultiply` and outputs valid `rgb24` PNG with 300 DPI `pHYs`.
5. **PNG `pHYs` chunk integrity:** Verify `pHYs` chunk exists, decodes to `(11811, 11811, 1)` for 300 DPI, has valid CRC32, and no duplicate `pHYs` chunks remain.
6. **Max-height cap:** Tall `400 × 1000` input with `--width-inches 12 --max-height-inches 16 --dpi 300` → verify height is capped at `4800 px` and width scales proportionally (`1920 px`).
7. **Idempotent batch run:** Directory with `a.png`, `b.png`, and pre-existing `a_tshirt_300dpi.png` run with `--skip-existing` → processes only `b.png`, ignores `a_tshirt_300dpi.png`.

---

## 3. Companion AI Agent Skill Specification (`SKILL.md`)

Pairing the deterministic script with an agent skill ensures the agent handles the **visual and creative judgment calls** that a script cannot automate reliably.

### 3.1 When the Skill Activates
- User asks to prepare, upscale, resize, or clean up images/logos/illustrations for T-shirt, hoodie, tote, or DTG/DTF printing (e.g., "scale up for 300 DPI T-shirt print", "prep these PNGs for printing").

### 3.2 Skill Workflow (for `SKILL.md`)

1. **Check environment:** Verify `tshirt_upscale.py` and `ffmpeg` run cleanly. If a binary is blocked (e.g., macOS Santa), report the exact blocked path/link and wait for allowlisting.
2. **Dry-run & visual triage:**
   - Run `tshirt_upscale.py --dry-run --json <inputs>` to inspect dimensions, alpha histograms, planned crop bounds, and upscale factors.
   - Visually inspect each input (and if it contains light/white areas, render/view it against a dark background so white-on-transparent text isn't missed!).
   - Watch for three red flags before processing:
     - **Opaque background** (`has_alpha: false` or `effectively_opaque: true`): Ask the user if they want background removal first or want the full rectangle printed as-is.
     - **Intentional soft glow / drop shadow:** If the artwork has a deliberate fade-out glow, pass `--alpha-threshold 0` instead of `8`.
     - **Extreme upscale factor (`> 3.0×`) or photographic/noisy source:** Warn that Lanczos may look soft and offer AI super-resolution (e.g., `realesrgan-ncnn-vulkan` / Upscayl 4×) as a first pass before running `tshirt_upscale.py` to crop, clean, resize, and tag 300 DPI.
3. **Confirm print sizing when ambiguous:**
   - Default to **12" wide** (`3600 px` at 300 DPI) with `--max-height-inches 16.0` for standard full-front T-shirt prints, unless the user requests standard chest (`10"`), pocket/left-chest (`3.5"–4"`), or exact print-shop dimensions.
   - For multi-image batches, use `--skip-existing` and keep width consistent across companion graphics (e.g., matching lettering width to graphic width).
4. **Run the deterministic script with `--qa-preview`:**
   - Execute `tshirt_upscale.py --qa-preview /tmp/tshirt_qa --json ...`.
5. **Visual QA sign-off:**
   - Open the generated dark-background (`#222222`) 1:1 edge crop and full-frame preview.
   - Verify: no gray/white haloing on edges, no clipped elements (especially white lettering), no lingering background haze, and crisp detail at 1:1 zoom.
   - Delete temporary QA preview files after verification.
6. **Report concisely:** Present clickable links to output files, output pixel dimensions, physical print size in inches/cm at 300 DPI, and file size.

### 3.3 Suggested File Layout for the Harness to Build

```text
tshirt-print-prep/
├── SKILL.md                  # Agent skill instructions following §3.2
├── scripts/
│   └── tshirt_upscale.py     # Standalone deterministic Python 3 CLI (§2)
└── tests/
    └── test_tshirt_upscale.py # Automated test suite (§2.5)
```
