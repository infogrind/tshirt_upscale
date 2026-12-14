# tshirt_upscale
Skill and script to upscale images to t-shirt quality.

`tshirt_upscale.py` turns transparent (or opaque) artwork PNGs into clean,
halo-free, **300 DPI** print-ready PNGs for DTG/DTF T-shirt printing. It crops
to the artwork, removes faint background residue, upscales with
premultiplied-alpha Lanczos via `ffmpeg`, and writes an exact PNG `pHYs` DPI
chunk. It needs only the Python 3.10+ standard library and `ffmpeg`
(`ffprobe` is optional). See [`tshirt-upscale-spec.md`](tshirt-upscale-spec.md) for the full spec.

```text
tshirt-print-prep/
├── SKILL.md                    # companion agent skill
├── scripts/tshirt_upscale.py   # deterministic CLI
└── tests/test_tshirt_upscale.py
```

## Usage

```bash
# 12" wide full-front print, capped at 16" tall, with QA previews
python3 tshirt-print-prep/scripts/tshirt_upscale.py -w 12 --max-height-inches 16 \
    --qa-preview /tmp/tshirt_qa art.png

# Plan only, machine-readable report
python3 tshirt-print-prep/scripts/tshirt_upscale.py --dry-run --json art.png

# Batch a folder, skipping files already done
python3 tshirt-print-prep/scripts/tshirt_upscale.py --skip-existing ~/Downloads
```

Run `--help` for all options. Exit codes: `0` success, `1` one or more files
failed, `2` bad arguments or ffmpeg missing/blocked.

## Tests

```bash
python3 -m pytest tshirt-print-prep/tests   # or: python3 -m unittest discover tshirt-print-prep/tests
```
