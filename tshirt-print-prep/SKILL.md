---
name: tshirt-print-prep
description: Prepare, upscale, resize or clean up images, logos and illustrations for T-shirt, hoodie, tote or DTG/DTF printing — e.g. "scale this up for a 300 DPI T-shirt print", "prep these PNGs for printing". Crops to the artwork, removes faint background residue, upscales halo-free with Lanczos and tags exact 300 DPI.
---

# T-shirt print prep

The deterministic work (probing, alpha cleanup, cropping, premultiplied-alpha
Lanczos scaling, PNG `pHYs` DPI tagging, QA previews, reports) is done by
`scripts/tshirt_upscale.py` (Python 3.10+ standard library + `ffmpeg`). Your
job is the **visual and creative judgement** around it.

`SCRIPT` below means `scripts/tshirt_upscale.py` relative to this skill's directory.

## 1. Check the environment

```bash
python3 SCRIPT --version
ffmpeg -version | head -1
```

- Exit code `2` with "ffmpeg not found / blocked" → tell the user exactly
  which binary/path failed. If it was killed (exit 137 / SIGKILL, e.g. by
  Santa on macOS), report the blocked path and wait for it to be allowlisted.
  `ffprobe` is optional (the script falls back to parsing PNG headers).
- Set `FFMPEG=/path/to/ffmpeg` if ffmpeg is not on `PATH`.

## 2. Dry run and visual triage

```bash
python3 SCRIPT --dry-run --json <inputs...>
```

Read each result's `source`, `alpha_stats`, `artwork_bbox`, `crop`,
`output_info.scale_factor` and `warnings`. Then **look at every input
image yourself**. If it has light or white areas, view it against a dark
background as well (white-on-transparent text is invisible on white viewers).

Red flags to resolve *before* processing:

| Signal | Action |
| --- | --- |
| `has_alpha: false` or `effectively_opaque: true` | The full rectangle will be printed. Ask whether they want background removal first or the rectangle as-is. |
| Warning about a smooth low-alpha band / you see an intentional glow or drop shadow | Re-run with `--alpha-threshold 0` so the fade isn't cut off. |
| `scale_factor > 3.0`, or a photographic / noisy / JPEG-artefacted source | Warn that Lanczos will look soft; offer AI super-resolution (e.g. `realesrgan-ncnn-vulkan`, Upscayl 4×) as a first pass, then run this script on the result to crop, clean, resize and tag DPI. |
| Fully transparent error | The file has no artwork above the threshold; tell the user. |

## 3. Confirm print size when ambiguous

- Default: **12" wide** (3600 px at 300 DPI) with `--max-height-inches 16`
  (standard adult full-front DTG zone, 12" × 16").
- Other common sizes: standard chest `-w 10`, pocket / left chest `-w 3.5` to `-w 4`,
  or the exact dimensions the print shop asks for.
- For batches, keep widths consistent across companion graphics (e.g.
  lettering matching the graphic's width) and use `--skip-existing`.
- If an output already exists, the script fails for that file unless you
  pass `--skip-existing` or `--overwrite`. Ask before overwriting.

## 4. Run it with QA previews

```bash
python3 SCRIPT -w 12 --max-height-inches 16 \
    --qa-preview /tmp/tshirt_qa --json <inputs...>
```

Outputs are `<stem>_tshirt_300dpi.png` next to each input (or in `-o DIR`).
Exit code `1` means at least one file failed (the others were still
processed); read each `error`.

Other useful flags: `--no-crop` (keep the original canvas), `--margin-px N`,
`--no-allow-downscale` (keep native resolution if already larger than the target),
`-r` / `--glob` for directory scans, `--dpi`.

## 5. Visual QA sign-off

Open both previews for every output:

- `<stem>_qa_full.png`: the whole design on dark `#222222` (left) and light
  `#e5e5e5` (right), as on dark and light shirts.
- `<stem>_qa_edge.png`: 1:1 unscaled crop of an artwork edge on `#222222`.

Check: no gray/white halo on edges, no clipped elements (especially white
lettering), no lingering background haze or specks, and crisp detail at 1:1.
If something is wrong, adjust (`--alpha-threshold`, `--margin-px`,
`--no-crop`, super-resolution first) and re-run with `--overwrite`.

Delete the temporary QA directory afterwards.

## 6. Report concisely

For each file give a clickable link to the output, its pixel size, the
print size in inches and cm at the DPI, and the file size (all are in the
JSON `output_info`). Mention any remaining warnings.
