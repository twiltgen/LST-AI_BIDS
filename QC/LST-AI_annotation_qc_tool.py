#!/usr/bin/env python3
"""
MRI Quality Control Tool
========================

Generates multi-panel QC snapshots from BIDS MRI data (replicating the R
PDF workflow) and serves an interactive web-based viewer for quality labelling
(extending the choroid plexus QC approach).

Each snapshot shows a 5 × 4 grid:
  Row    : axial slice at 40 / 50 / 65 / 70 / 80 % of the z-axis
  Column 1: T1w (greyscale, intensity clipped at 99.99th percentile)
  Column 2: FLAIR (greyscale, same percentile clipping)
  Column 3: T1w + ANNOT lesion location annotation mask (plasma colourmap, α = 1.0)

Usage
-----
  # 1. Generate PNG snapshots and manifest
  python mri_qc_tool.py generate \\
      --cohort  cohort.csv \\
      --bids-dir /path/to/BIDS \\
      --output-dir ./qc_output

  # 2. Start interactive viewer
  python mri_qc_tool.py serve --output-dir ./qc_output

  # 3. Generate + serve in one step
  python mri_qc_tool.py run \\
      --cohort  cohort.csv \\
      --bids-dir /path/to/BIDS \\
      --output-dir ./qc_output

Required Python packages
------------------------
  pip install nibabel numpy matplotlib pandas

BIDS layout expected
--------------------
  <bids-dir>/
    derivatives/<lstai-version>/sub-<ID>/ses-<SES>/temp/
        sub-<ID>_ses-<SES>_space-mni_T1w.nii.gz
    derivatives/<lstai-version>/sub-<ID>/ses-<SES>/temp/
        sub-<ID>_ses-<SES>_space-mni_FLAIR.nii.gz
    derivatives/<lstai-version>/sub-<ID>/ses-<SES>/temp/
        sub-<ID>_ses-<SES>_atlas_mask_warped.nii.gz

Cohort CSV expected columns
---------------------------
  mr.folder   patient identifier  →  sub-<mr.folder>
  mr.date     scan date           →  ses-<YYYYMMDD>
              (accepts YYYY-MM-DD, YYYYMMDD, or session tags like M00/M24)
"""

import argparse
import json
import os
import sys
import shutil
import textwrap
import threading
import urllib.parse
import webbrowser
from datetime import datetime
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

# ---------------------------------------------------------------------------
# Optional imaging imports (only needed for the 'generate' subcommand)
# ---------------------------------------------------------------------------
try:
    import nibabel as nib
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    HAS_IMAGING = True
except ImportError as _exc:
    HAS_IMAGING = False
    _IMPORT_ERROR = str(_exc)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SLICE_FRACTIONS = [0.10, 0.30, 0.50, 0.70, 0.80]
COL_TITLES      = ["T1w (MNI)", "T1w + annotation (MNI)", "T1w sagittal (MNI)", "T1w sagittal + annotation (MNI)"]
ANNOT_ALPHA     = 0.7   
FIG_DPI         = 150
FIG_COL_WIDTH   = 4.0   # inches per column
FIG_ROW_HEIGHT  = 4.0   # inches per row

# FreeSurfer colour LUT – common brain-structure labels produced by SAMSEG.
# Format:  label_id → (R, G, B, A, name)   values 0-255.
# Source:  $FREESURFER_HOME/FreeSurferColorLUT.txt
FREESURFER_LUT = {
    0:   (  0,   0,   0,   0, "Unknown"),
    1:   ( 70, 130, 180, 255, "Cerebral-Exterior"),
    2:   (205,  62,  78, 255, "Cerebral-Cortex"),
    3:   (245, 245, 245, 255, "Cerebral-White-MAtter"),
    4:   ( 30, 144, 255, 255, "CSF"),
    5:   ( 50, 205,  50, 255, "Cerebellum"),
}

# ---------------------------------------------------------------------------
# Image processing helpers
# ---------------------------------------------------------------------------

def load_volume(path):
    """Load a NIfTI file and return the voxel data as float32."""
    return nib.load(str(path)).get_fdata(dtype=np.float32)


def clip_and_normalise(data):
    """Clip at the 99.99th percentile of positive voxels; return [0, 1] array.

    Replicates the R script logic:
        percentile_9999 = quantile(img[img>0], 0.9999)
        img[img < 0] = 0; img[img > percentile_9999] = 0
        rg = range(img); rg[2] = 0.99 * rg[2]
    """
    vol = data.copy()
    vol[vol < 0] = 0.0
    pos = vol[vol > 0]
    if pos.size == 0:
        return vol
    vmax = float(np.percentile(pos, 99.99)) * 0.99   # 0.99 matches R's rg[2] = 0.99*rg[2]
    if vmax <= 0:
        return vol
    vol = np.clip(vol, 0.0, vmax) / vmax
    return vol


def axial_slice(data, fraction):
    """Extract one axial (z-axis) slice at the given fractional depth.

    Uses ceiling as in the R script: z_dim = ceiling(z * length(img[1,1,]))
    """
    z = int(np.ceil(fraction * (data.shape[2] - 1)))
    z = max(0, min(z, data.shape[2] - 1))
    return data[:, :, z]


def sagittal_slice(data, fraction):
    """Extract one sagittal (x-axis) slice at the given fractional depth."""
    x = int(np.ceil(fraction * (data.shape[0] - 1)))
    x = max(0, min(x, data.shape[0] - 1))
    return data[x, :, :]


def samseg_to_rgba(seg_slice):
    """Map a 2-D integer label array to an RGBA float32 image.

    Label 0 (background) is fully transparent.  Unknown labels get grey.
    """
    h, w = seg_slice.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    for label_id in np.unique(seg_slice.astype(np.int32)):
        if label_id == 0:
            continue
        entry = FREESURFER_LUT.get(int(label_id))
        if entry:
            r, g, b, a = entry[:4]
        else:
            r, g, b, a = 128, 128, 128, 255   # grey for unlisted labels
        mask = seg_slice.astype(np.int32) == label_id
        rgba[mask] = [r / 255.0, g / 255.0, b / 255.0, a / 255.0]
    return rgba


def lstai_to_rgba(lesion_slice):
    """Map a binary LST-AI lesion mask to a plasma-coloured RGBA overlay.

    Non-zero voxels are rendered in bright yellow-orange (plasma 0.85).
    """
    rgba = np.zeros((*lesion_slice.shape, 4), dtype=np.float32)
    mask = lesion_slice > 0.5
    if mask.any():
        rgba[mask] = [0.8, 1.0, 0.0, 1.0]   # neon chartreuse-yellow (#CCFF00)
    return rgba


# ---------------------------------------------------------------------------
# Per-case image generation
# ---------------------------------------------------------------------------

def generate_case_image(sub, ses, bids_dir, lstai_ver,
                        output_path, slices=None,
                        annot_alpha=ANNOT_ALPHA):
    """Generate a multi-panel QC PNG for one BIDS session.

    Returns
    -------
    availability : dict
        Keys has_t1, has_flair, has_annot (bool).
        If neither T1 nor FLAIR exists, raises FileNotFoundError.
    """
    if slices is None:
        slices = SLICE_FRACTIONS

    bids = Path(bids_dir)
    anat = bids / f"sub-{sub}" / f"ses-{ses}" / "anat"
    der  = bids / "derivatives"

    t1_path     = (der / lstai_ver  / f"sub-{sub}" / f"ses-{ses}" / "temp"
                   / f"sub-{sub}_ses-{ses}_space-mni_T1w.nii.gz")
    flair_path  = (der / lstai_ver  / f"sub-{sub}" / f"ses-{ses}" / "temp"
                   / f"sub-{sub}_ses-{ses}_space-mni_FLAIR.nii.gz")
    annot_path  = (der / "FastSurfer-v2.4.2"  / f"sub-{sub}" / f"ses-{ses}" / "anat"
                   / f"sub-{sub}_ses-{ses}_space-mni_seg_ms.nii.gz")

    has_t1     = t1_path.exists()
    has_flair  = flair_path.exists()
    has_annot  = annot_path.exists()
    availability = dict(has_t1=has_t1, has_flair=has_flair, has_annot=has_annot)

    if not has_t1:
        raise FileNotFoundError(
            f"T1w not found for sub-{sub} ses-{ses}")

    # --- Load volumes -------------------------------------------------------
    t1_norm   = clip_and_normalise(load_volume(t1_path)) if has_t1    else None
    annot_vol = load_volume(annot_path)                  if has_annot else None

    # Sanity-check spatial dimensions
    if has_annot and annot_vol.shape != t1_norm.shape:
        print(f"    [WARN] ANNOT shape {annot_vol.shape} != T1w {t1_norm.shape}; overlay skipped")
        has_annot = False
        annot_vol = None

    # --- Compute tight bounding boxes to minimise black background ----------
    # For each reference volume (T1, FLAIR) find the 2-D box that covers all
    # signal voxels (intensity > threshold) across every selected slice, then
    # add a small margin.  The same box is applied to every panel in that row
    # pair so spatial correspondence is preserved.
    _CROP_PAD = 8      # voxel margin around the bounding box
    _CROP_THR = 0.01   # signal threshold on the normalised [0, 1] scale

    def _crop_box(vol_norm):
        nx, ny = vol_norm.shape[0], vol_norm.shape[1]
        x0, x1, y0, y1 = nx, 0, ny, 0
        for frac in slices:
            sl = axial_slice(vol_norm, frac)
            xs, ys = np.where(sl > _CROP_THR)
            if xs.size == 0:
                continue
            x0 = min(x0, int(xs.min()))
            x1 = max(x1, int(xs.max()))
            y0 = min(y0, int(ys.min()))
            y1 = max(y1, int(ys.max()))
        if x1 < x0:                                  # no signal found – full extent
            return 0, nx - 1, 0, ny - 1
        return (max(0,      x0 - _CROP_PAD),
                min(nx - 1, x1 + _CROP_PAD),
                max(0,      y0 - _CROP_PAD),
                min(ny - 1, y1 + _CROP_PAD))

    def _sag_crop_box(vol_norm):
        ny, nz = vol_norm.shape[1], vol_norm.shape[2]
        y0, y1, z0, z1 = ny, 0, nz, 0
        for frac in slices:
            sl = sagittal_slice(vol_norm, frac)
            ys, zs = np.where(sl > _CROP_THR)
            if ys.size == 0:
                continue
            y0 = min(y0, int(ys.min()))
            y1 = max(y1, int(ys.max()))
            z0 = min(z0, int(zs.min()))
            z1 = max(z1, int(zs.max()))
        if y1 < y0:
            return 0, ny - 1, 0, nz - 1
        return (max(0,      y0 - _CROP_PAD),
                min(ny - 1, y1 + _CROP_PAD),
                max(0,      z0 - _CROP_PAD),
                min(nz - 1, z1 + _CROP_PAD))

    t1_box     = _crop_box(t1_norm)     if t1_norm is not None else None
    t1_sag_box = _sag_crop_box(t1_norm) if t1_norm is not None else None
    # rows 0-1 axial T1, rows 2-3 sagittal T1
    row_boxes = [t1_box, t1_box, t1_sag_box, t1_sag_box]

    # --- Build figure -------------------------------------------------------
    # Layout: 4 rows (one per modality) × n_cols (one per slice depth)
    # This landscape orientation fits better in a browser window than the
    # previous portrait 5×4 grid.
    n_rows = 4             # T1 axial / T1+annot axial / T1 sagittal / T1+annot sagittal
    n_cols = len(slices)   # one column per slice depth
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(FIG_COL_WIDTH * n_cols,
                                      FIG_ROW_HEIGHT * n_rows),
                             squeeze=False)
    fig.patch.set_facecolor("black")
    plt.subplots_adjust(left=0.0, right=1.0, top=0.93, bottom=0.0,
                        hspace=0.02, wspace=0.02)

    # Each tuple: (background volume, segmentation volume, alpha, overlay type, view)
    row_vols = [
        (t1_norm, None,      annot_alpha, None,    "axial"),     # row 0: T1 axial
        (t1_norm, annot_vol, annot_alpha, "annot", "axial"),     # row 1: T1 + annotation axial
        (t1_norm, None,      annot_alpha, None,    "sagittal"),  # row 2: T1 sagittal
        (t1_norm, annot_vol, annot_alpha, "annot", "sagittal"),  # row 3: T1 sagittal + annotation
    ]

    for ri, (bg_vol, seg_vol, alpha, overlay_type, view) in enumerate(row_vols):
        box = row_boxes[ri]
        slice_fn = sagittal_slice if view == "sagittal" else axial_slice
        for ci, frac in enumerate(slices):
            ax = axes[ri, ci]
            ax.set_facecolor("black")
            ax.axis("off")

            if bg_vol is None:
                continue

            sl = slice_fn(bg_vol, frac)
            if box is not None:
                x0c, x1c, y0c, y1c = box
                sl = sl[x0c:x1c + 1, y0c:y1c + 1]
            # aspect='auto' fills each subplot completely; the crop already
            # ensures tight framing so no anatomical distortion is visible.
            ax.imshow(sl.T, cmap="gray", origin="lower", aspect="auto",
                      vmin=0.0, vmax=1.0, interpolation="bilinear")

            if seg_vol is not None:
                seg_sl = slice_fn(seg_vol, frac)
                if box is not None:
                    seg_sl = seg_sl[x0c:x1c + 1, y0c:y1c + 1]
                overlay_rgba = samseg_to_rgba(seg_sl)
                ax.imshow(overlay_rgba.transpose(1, 0, 2), origin="lower",
                          aspect="auto", alpha=alpha,
                          interpolation="bilinear")

    # Column headers: axial slice depths
    for ci, frac in enumerate(slices):
        axes[0, ci].set_title(f"z = {int(frac * 100)}%", color="white",
                              fontsize=18, fontweight="bold", pad=3)

    # Row labels: modality name as text overlay in the first column
    for ri, title in enumerate(COL_TITLES):
        axes[ri, 0].text(
            0.02, 0.97, title,
            transform=axes[ri, 0].transAxes,
            color="white", fontsize=22, fontweight="bold",
            va="top", ha="left",
            bbox=dict(facecolor="black", alpha=0.6, pad=2, linewidth=0),
        )

    # Case identifier: top-left of the figure header strip (above all subplots)
    fig.text(
        0.005, 0.972, f"sub-{sub}  ses-{ses}",
        color="yellow", fontsize=22, fontweight="bold",
        va="top", ha="left",
        bbox=dict(facecolor="black", alpha=0.5, pad=2, linewidth=0),
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=FIG_DPI, bbox_inches=None,
                facecolor="black", edgecolor="none")
    plt.close(fig)

    return availability


# ---------------------------------------------------------------------------
# Cohort CSV parsing
# ---------------------------------------------------------------------------

def parse_session(raw):
    """Convert various date/session strings to a BIDS session tag (no 'ses-' prefix)."""
    s = str(raw).strip()
    # Already a session tag: M00, M24, ses-20230403, etc.
    if s.startswith("ses-"):
        return s[4:]
    if s.startswith("M") and s[1:].isdigit():
        return s
    # YYYY-MM-DD or YYYY/MM/DD
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y%m%d")
        except ValueError:
            pass
    # Already YYYYMMDD
    if len(s) == 8 and s.isdigit():
        return s
    return s   # fall back to raw value


def read_cohort(csv_path):
    """Return list of {'sub': ..., 'ses': ...} dicts from the cohort CSV.

    Accepts column names: mr.folder / subject / sub / participant_id
                          mr.date  / session / ses / date
    """
    df = pd.read_csv(csv_path)
    col_lower = {c.lower(): c for c in df.columns}

    def find_col(*candidates):
        for cand in candidates:
            if cand in col_lower:
                return col_lower[cand]
        raise ValueError(
            f"Cannot find column matching {candidates} in {list(df.columns)}")

    sub_col = find_col("mr.folder", "subject", "sub", "participant_id")
    ses_col = find_col("mr.date",   "session", "ses", "date")

    cases = []
    for _, row in df.iterrows():
        sub = str(row[sub_col]).strip()
        ses = parse_session(row[ses_col])
        if sub and ses:
            cases.append({"sub": sub, "ses": ses})
    return cases


# ---------------------------------------------------------------------------
# 'generate' subcommand
# ---------------------------------------------------------------------------

def cmd_generate(args):
    if not HAS_IMAGING:
        sys.exit(
            f"[ERROR] Imaging libraries missing: {_IMPORT_ERROR}\n"
            "  Install with:  pip install nibabel numpy matplotlib pandas"
        )

    output_dir = Path(args.output_dir)
    img_dir    = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"[generate] Cohort    : {args.cohort}")
    print(f"[generate] BIDS dir  : {args.bids_dir}")
    print(f"[generate] Output dir: {output_dir}")

    cases = read_cohort(args.cohort)
    print(f"[generate] Cases     : {len(cases)}")

    slices = [float(s) for s in args.slices]

    # Initialise label file if it does not yet exist
    labels_path = output_dir / "qc_labels.json"
    if not labels_path.exists():
        labels_path.write_text("{}", encoding="utf-8")

    manifest = []
    n_ok = n_skip = n_err = 0

    for i, case in enumerate(cases, 1):
        sub, ses = case["sub"], case["ses"]
        key     = f"sub-{sub}_ses-{ses}"
        out_png = img_dir / f"{key}.png"

        print(f"  [{i:>4}/{len(cases)}] {key}", end="", flush=True)

        # Re-use cached PNG unless --force was passed
        if out_png.exists() and not getattr(args, "force", False):
            print(" (cached)")
            avail = {k: True for k in ("has_t1", "has_flair",
                                       "has_annot")}
        else:
            try:
                avail = generate_case_image(
                    sub=sub, ses=ses,
                    bids_dir=args.bids_dir,
                    lstai_ver=args.lstai_version,
                    output_path=out_png,
                    slices=slices,
                    annot_alpha=args.annot_alpha,
                )
                flags = "  ".join(k for k, v in avail.items() if v)
                print(f"  OK  [{flags}]")
                n_ok += 1
            except FileNotFoundError as exc:
                print(f"  [SKIP] {exc}")
                n_skip += 1
                continue
            except Exception as exc:
                print(f"  [ERROR] {exc}")
                n_err += 1
                continue

        manifest.append({
            "key":       key,
            "sub":       sub,
            "ses":       ses,
            "snap":      f"images/{key}.png",
            "has_t1":    avail["has_t1"],
            "has_flair": avail["has_flair"],
            "has_annot":avail["has_annot"],
        })

    # Save manifest
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Write HTML viewer
    _write_html_viewer(output_dir)

    print(f"\n[generate] Done  –  {n_ok} generated, {n_skip} skipped, {n_err} errors")
    print(f"[generate] Manifest : {manifest_path}")
    print(f"[generate] Viewer   : {output_dir / 'index.html'}")
    print(f"\nTo start the viewer:\n"
          f"  python {Path(__file__).name} serve --output-dir {output_dir}\n")


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

class QCHandler(SimpleHTTPRequestHandler):
    """Static file server + tiny JSON API for quality labels."""

    def log_message(self, fmt, *args):
        # Suppress 200/304 access-log noise; keep errors and API calls visible
        if args and len(args) >= 2 and str(args[1]) not in ("200", "304"):
            super().log_message(fmt, *args)
        elif args and "/api/" in str(args[0]):
            super().log_message(fmt, *args)

    # --- routing -----------------------------------------------------------

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_file(Path(self.server.root) / "index.html")
        elif parsed.path == "/api/labels":
            self._api_get_labels()
        elif parsed.path == "/api/manifest":
            self._send_file(Path(self.server.root) / "manifest.json")
        else:
            # Delegate everything else (images, etc.) to SimpleHTTPRequestHandler
            # after anchoring it to our root directory
            self.directory = str(self.server.root)
            super().do_GET()

    def do_POST(self):
        if self.path == "/api/labels":
            self._api_post_labels()
        else:
            self.send_response(404)
            self.end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    # --- helpers -----------------------------------------------------------

    def _send_file(self, path):
        path = Path(path)
        if not path.is_file():
            self.send_response(404)
            self.end_headers()
            return
        ext_map = {
            ".html": "text/html; charset=utf-8",
            ".js":   "application/javascript",
            ".css":  "text/css",
            ".png":  "image/png",
            ".json": "application/json",
        }
        ctype = ext_map.get(path.suffix.lower(), "application/octet-stream")
        data  = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type",   ctype)
        self.send_header("Content-Length", len(data))
        self.send_header("Cache-Control",  "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _api_get_labels(self):
        labels_file = Path(self.server.root) / "qc_labels.json"
        if not labels_file.exists():
            labels_file.write_text("{}", encoding="utf-8")
        self._send_file(labels_file)

    def _api_post_labels(self):
        length = int(self.headers.get("Content-Length", 0))
        body   = self.rfile.read(length)
        try:
            incoming = json.loads(body)
        except json.JSONDecodeError:
            self.send_response(400)
            self.end_headers()
            return

        labels_file = Path(self.server.root) / "qc_labels.json"

        # Merge with existing data
        existing = {}
        if labels_file.exists():
            try:
                existing = json.loads(labels_file.read_text())
            except Exception:
                pass
        existing.update(incoming)

        # Periodic backup
        save_count = getattr(self.server, "_save_count", 0) + 1
        self.server._save_count = save_count
        if save_count % 100 == 0:
            ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
            bak = labels_file.with_name(f"qc_labels_backup_{ts}.json")
            shutil.copy2(labels_file, bak)
            print(f"  [backup] {bak}")

        labels_file.write_text(json.dumps(existing, indent=2), encoding="utf-8")

        self.send_response(200)
        self.send_header("Content-Type",  "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps({"saved": len(existing)}).encode())


# ---------------------------------------------------------------------------
# 'serve' subcommand
# ---------------------------------------------------------------------------

def cmd_serve(args):
    output_dir = Path(args.output_dir)

    if not (output_dir / "manifest.json").exists():
        sys.exit(
            f"[ERROR] No manifest.json found in {output_dir}.\n"
            "  Run the 'generate' subcommand first."
        )

    # Refresh HTML viewer to the latest template
    _write_html_viewer(output_dir)

    server          = HTTPServer(("0.0.0.0", args.port), QCHandler)
    server.root     = output_dir
    server._save_count = 0

    url = f"http://localhost:{args.port}"
    print(f"[serve] QC viewer   : {url}")
    print(f"[serve] Output dir  : {output_dir}")
    print(f"[serve] Press Ctrl+C to stop\n")

    if not getattr(args, "no_browser", False):
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[serve] Server stopped.")


# ---------------------------------------------------------------------------
# HTML viewer template
# ---------------------------------------------------------------------------

def _write_html_viewer(output_dir):
    (Path(output_dir) / "index.html").write_text(
        _HTML_TEMPLATE, encoding="utf-8"
    )


_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MRI QC Viewer</title>
<style>
/* ── reset ──────────────────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

/* ── root layout: image left | controls right ───────────────────────────── */
body {
  font-family: 'Segoe UI', system-ui, sans-serif;
  background: #0d0d1a; color: #eee;
  display: flex; flex-direction: row; height: 100vh; overflow: hidden;
}

/* ── left: image viewer (fills remaining width, full height) ────────────── */
#viewer {
  flex: 1; min-width: 0;
  display: flex; flex-direction: column; overflow: hidden;
  background: #0d0d1a;
}

#img-header {
  background: #16213e; border-bottom: 1px solid #0f3460;
  padding: 5px 12px; display: flex; align-items: center;
  gap: 10px; flex-shrink: 0; font-size: 12px;
}
#nav-counter { color: #2ecc71; font-weight: 700; font-size: 13px; white-space: nowrap; }
#case-key    { color: #bbb; font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#avail-tags  { display: flex; gap: 4px; flex-shrink: 0; }
.avail-tag {
  padding: 1px 7px; border-radius: 10px; font-size: 10px; font-weight: 600;
}
.avail-yes { background: #1a3a2a; color: #52c41a; }
.avail-no  { background: #3a1a1a; color: #ff4d4f; }

#img-wrap {
  flex: 1; overflow: auto; display: flex;
  align-items: flex-start; justify-content: center; padding: 4px;
}
#qc-image {
  max-width: 100%; display: block;
  image-rendering: -webkit-optimize-contrast;
}
#img-wrap.fit-page { overflow: hidden; align-items: center; }
#img-wrap.fit-page > #qc-image { max-width: 100%; max-height: 100%; width: auto; height: auto; }
#img-placeholder { color: #444; font-size: 1rem; margin: auto; align-self: center; }

/* fit-toggle */
#fit-toggle {
  margin-left: auto; padding: 3px 9px; border-radius: 4px;
  border: 1px solid #0f3460; background: #0f3460; color: #aaa;
  cursor: pointer; font-size: 11px; white-space: nowrap; flex-shrink: 0;
}
#fit-toggle:hover  { background: #1a4a7a; }
#fit-toggle.active { background: #2ecc71; color: #000; border-color: #2ecc71; }

/* ── right: controls panel (fixed width, full height) ───────────────────── */
#panel {
  width: 272px; flex-shrink: 0;
  display: flex; flex-direction: column; overflow: hidden;
  background: #16213e; border-left: 2px solid #0f3460;
}

/* title */
#panel-title {
  padding: 10px 12px 6px;
  font-size: 15px; font-weight: 700; color: #2ecc71;
  border-bottom: 1px solid #0f3460; flex-shrink: 0;
}

/* progress */
#panel-progress {
  padding: 8px 12px; flex-shrink: 0; border-bottom: 1px solid #0f3460;
}
#progress-wrap {
  height: 10px; background: #0f3460; border-radius: 6px; overflow: hidden;
}
#progress-bar {
  height: 100%; background: linear-gradient(90deg, #2ecc71, #0f9e53);
  transition: width 0.3s ease; border-radius: 6px;
}
#progress-text { font-size: 11px; color: #888; margin-top: 4px; }

/* filter row */
#filter-row {
  padding: 7px 12px; flex-shrink: 0;
  display: flex; flex-wrap: wrap; gap: 4px; align-items: center;
  border-bottom: 1px solid #0f3460;
}
.filter-btn {
  padding: 3px 9px; border-radius: 10px; border: none;
  background: #0f3460; color: #ccc; cursor: pointer; font-size: 11px;
  transition: background 0.15s;
}
.filter-btn.active { background: #2ecc71; color: #000; font-weight: 600; }
#export-btn {
  margin-left: auto; padding: 3px 9px; border-radius: 5px; border: none;
  background: #533483; color: #fff; cursor: pointer; font-size: 11px; font-weight: 600;
}
#export-btn:hover { background: #6a45a0; }

/* session list */
#session-count-bar {
  padding: 5px 12px; font-size: 11px; color: #666;
  background: #0f3460; flex-shrink: 0;
}
#session-list { flex: 1; overflow-y: auto; padding: 4px; }
.session-item {
  padding: 5px 8px; margin: 2px 0; border-radius: 4px; cursor: pointer;
  font-size: 11px; display: flex; justify-content: space-between;
  align-items: center; transition: background 0.12s; gap: 4px;
}
.session-item:hover  { background: #0f3460; }
.session-item.current { background: #2ecc71; color: #000; }
.session-item.current .session-ses { color: #005522; }
.session-sub { font-weight: 600; font-size: 11px; }
.session-ses { font-size: 10px; color: #777; }
.session-item.current .session-sub { color: #002211; }
.label-badge {
  padding: 1px 5px; border-radius: 3px; font-size: 10px;
  font-weight: 700; flex-shrink: 0;
}
.badge-good      { background: #2ecc71; color: #000; }
.badge-bad       { background: #e74c3c; color: #fff; }
.badge-unsure    { background: #f39c12; color: #000; }
.badge-unlabeled { background: #444;    color: #777; }

/* action area */
#action-area {
  flex-shrink: 0; border-top: 2px solid #0f3460;
  padding: 10px 12px; display: flex; flex-direction: column; gap: 8px;
}
#comment-input {
  width: 100%; padding: 6px 10px; border-radius: 5px;
  border: 1px solid #0f3460; background: #0d0d1a;
  color: #ccc; font-size: 12px;
}
#comment-input::placeholder { color: #444; }

.mod-row {
  display: flex; align-items: center; gap: 4px;
}
.mod-label {
  width: 52px; font-size: 11px; font-weight: 700;
  color: #aaa; flex-shrink: 0; text-align: right; padding-right: 4px;
}
.qc-btn {
  flex: 1; padding: 6px 2px; border-radius: 6px;
  border: 3px solid transparent; cursor: pointer;
  font-size: 11px; font-weight: 700;
  transition: filter 0.15s, transform 0.1s;
}
.qc-btn:hover  { filter: brightness(1.2); }
.qc-btn:active { transform: scale(0.96); }
.qc-btn.selected { border-color: #fff; box-shadow: 0 0 8px rgba(255,255,255,0.3); }
.btn-good   { background: #2ecc71; color: #000; }
.btn-bad    { background: #e74c3c; color: #fff; }
.btn-unsure { background: #f39c12; color: #000; }

.nav-row { display: flex; gap: 5px; }
.nav-btn {
  flex: 1; padding: 7px 4px; border-radius: 6px;
  border: 1px solid #0f3460; background: #0f3460;
  color: #ccc; cursor: pointer; font-size: 12px; font-weight: 600;
  text-align: center;
}
.nav-btn:hover { background: #1a4a7a; }
#clear-btn { background: #3a1a1a; color: #e74c3c; border-color: #5c1a1a; }
#clear-btn:hover { background: #5c1a1a; }

#shortcuts {
  display: flex; gap: 4px; justify-content: center; flex-wrap: wrap;
}
.shortcut-chip {
  display: flex; align-items: center; gap: 4px;
  padding: 4px 8px; border-radius: 6px; font-size: 11px; font-weight: 700;
}
.shortcut-chip kbd {
  display: inline-block; padding: 1px 5px; border-radius: 3px;
  background: rgba(0,0,0,0.35); font-size: 11px; font-family: inherit;
  font-weight: 900; border: 1px solid rgba(255,255,255,0.25);
}
.chip-good   { background: #1a5c3a; color: #2ecc71; }
.chip-bad    { background: #5c1a1a; color: #e74c3c; }
.chip-unsure { background: #5c3d0a; color: #f39c12; }
.chip-nav    { background: #0f3460; color: #aaa; }
</style>
</head>
<body>

<!-- ── Left: image viewer ─────────────────────────────────────────────────── -->
<div id="viewer">
  <div id="img-header">
    <span id="nav-counter">&ndash;</span>
    <span id="case-key"></span>
    <div id="avail-tags"></div>
    <button id="fit-toggle" onclick="toggleFitMode()"
            title="Toggle between scrollable full size and fit-to-page">
      &#8597; Fit page
    </button>
  </div>
  <div id="img-wrap">
    <img id="qc-image" style="display:none" alt="QC panel">
    <div id="img-placeholder">Select a session from the list</div>
  </div>
</div>

<!-- ── Right: controls panel ─────────────────────────────────────────────── -->
<div id="panel">

  <div id="panel-title">MRI QC Viewer</div>

  <div id="panel-progress">
    <div id="progress-wrap"><div id="progress-bar" style="width:0%"></div></div>
    <div id="progress-text">Loading&hellip;</div>
  </div>

  <div id="filter-row">
    <button class="filter-btn active" onclick="setFilter(this,'all')">All</button>
    <button class="filter-btn" onclick="setFilter(this,'unlabeled')">Unlabeled</button>
    <button class="filter-btn" onclick="setFilter(this,'labeled')">Labeled</button>
    <button class="filter-btn" onclick="setFilter(this,'bad')">Has Bad</button>
    <button class="filter-btn" onclick="setFilter(this,'unsure')">Has Unsure</button>
    <button id="export-btn" onclick="exportCSV()">&#11015; CSV</button>
  </div>

  <div id="session-count-bar">Sessions: <span id="session-count">0</span></div>
  <div id="session-list"></div>

  <div id="action-area">
    <input id="comment-input" type="text"
           placeholder="Comment (optional)&hellip;"
           oninput="scheduleCommentSave()">
    <div class="mod-row" data-mod="T1w">
      <span class="mod-label">T1w</span>
      <button class="qc-btn btn-good"   data-val="1"  onclick="setLabel('T1w','1')">Good</button>
      <button class="qc-btn btn-bad"    data-val="0"  onclick="setLabel('T1w','0')">Bad</button>
      <button class="qc-btn btn-unsure" data-val="-1" onclick="setLabel('T1w','-1')">Unsure</button>
    </div>
    <div class="mod-row" data-mod="ANNOT">
      <span class="mod-label">ANNOT</span>
      <button class="qc-btn btn-good"   data-val="1"  onclick="setLabel('ANNOT','1')">Good</button>
      <button class="qc-btn btn-bad"    data-val="0"  onclick="setLabel('ANNOT','0')">Bad</button>
      <button class="qc-btn btn-unsure" data-val="-1" onclick="setLabel('ANNOT','-1')">Unsure</button>
    </div>
    <div class="nav-row">
      <button class="nav-btn" onclick="navigate(-1)">&#8592; Prev</button>
      <button class="nav-btn" onclick="navigate(+1)">Next &#8594;</button>
      <button class="nav-btn" id="clear-btn" onclick="clearLabels()" title="Clear grading for this case">&#10005; Clear</button>
    </div>
    <div id="shortcuts">
      <span class="shortcut-chip chip-nav"><kbd>&#8592;</kbd><kbd>&#8594;</kbd> navigate</span>
      <span class="shortcut-chip chip-good"><kbd>1</kbd> All Good</span>
      <span class="shortcut-chip chip-bad"><kbd>2</kbd> All Bad</span>
      <span class="shortcut-chip chip-unsure"><kbd>3</kbd> All Unsure</span>
    </div>
  </div>

</div>

<script>
// ── State ───────────────────────────────────────────────────────────────────
const MODALITIES  = ['T1w', 'ANNOT'];
let manifest      = [];   // full list from manifest.json
let labels        = {};   // key -> {T1w, ANNOT, comment}
let filtered      = [];   // indices into manifest[] after current filter
let currentFilter = 'all';
let currentIdx    = 0;    // index into filtered[]
let commentTimer  = null;

// ── Initialisation ──────────────────────────────────────────────────────────
async function init() {
  try {
    const [mRes, lRes] = await Promise.all([
      fetch('/api/manifest'),
      fetch('/api/labels')
    ]);
    manifest = await mRes.json();
    const raw = await lRes.json();
    // Normalise to per-modality objects; migrate legacy single-label formats
    const legacyMap = {'Good':'1', 'Bad':'0', 'Unsure':'-1'};
    const emptyEntry = () => ({T1w:'', ANNOT:'', comment:''});
    for (const item of manifest) {
      const v = raw[item.key];
      if (!v) {
        labels[item.key] = emptyEntry();
      } else if (typeof v === 'string') {
        // Very old format: bare string "Good"/"Bad"/"Unsure" or "1"/"0"/"-1"
        const lbl = legacyMap[v] ?? v;
        labels[item.key] = {T1w:lbl, ANNOT:lbl, comment:''};
      } else if (v.label !== undefined) {
        // Old format: {label, comment} → apply to all modalities
        const lbl = legacyMap[v.label] ?? v.label;
        labels[item.key] = {T1w:lbl, ANNOT:lbl, comment:v.comment||''};
      } else {
        // Current per-modality format
        labels[item.key] = {
          T1w:    v.T1w    || '',
          ANNOT: v.ANNOT || '', comment: v.comment || ''
        };
      }
    }
  } catch (e) {
    document.getElementById('img-placeholder').textContent =
      'Error loading data: ' + e.message;
    return;
  }
  applyFilter();
  if (filtered.length > 0) showCase(0);
  updateProgress();
}

// ── Filtering ───────────────────────────────────────────────────────────────
function setFilter(btn, f) {
  currentFilter = f;
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  applyFilter();
  if (filtered.length > 0) { currentIdx = 0; showCase(0); }
  else                      { clearViewer(); }
}

function isFullyLabeled(key) {
  const e = labels[key];
  return !!e && MODALITIES.every(m => e[m] !== '' && e[m] != null);
}

function applyFilter() {
  filtered = manifest
    .map((_, i) => i)
    .filter(i => {
      const key = manifest[i].key;
      const e   = labels[key] || {};
      if (currentFilter === 'all')       return true;
      if (currentFilter === 'unlabeled') return !isFullyLabeled(key);
      if (currentFilter === 'labeled')   return isFullyLabeled(key);
      if (currentFilter === 'bad')       return MODALITIES.some(m => e[m] === '0');
      if (currentFilter === 'unsure')    return MODALITIES.some(m => e[m] === '-1');
      return false;
    });
  document.getElementById('session-count').textContent = filtered.length;
  renderSidebar();
}

// ── Sidebar ─────────────────────────────────────────────────────────────────
function renderSidebar() {
  const sb = document.getElementById('session-list');
  sb.innerHTML = '';
  for (let fi = 0; fi < filtered.length; fi++) {
    const item = manifest[filtered[fi]];
    const e    = labels[item.key] || {};
    const div  = document.createElement('div');
    div.className = 'session-item' + (fi === currentIdx ? ' current' : '');
    div.dataset.fi = fi;
    div.onclick = () => { showCase(fi); };

    const count   = MODALITIES.filter(m => e[m] !== '' && e[m] != null).length;
    const hasBad  = MODALITIES.some(m => e[m] === '0');
    const fully   = count === MODALITIES.length;
    const badgeClass = fully && hasBad ? 'badge-bad'
                     : fully           ? 'badge-good'
                     : count > 0       ? 'badge-unsure'
                                       : 'badge-unlabeled';
    const badgeText  = count + '/' + MODALITIES.length;

    div.innerHTML =
      '<div style="flex:1;overflow:hidden">' +
        '<div class="session-sub">' + escHtml(item.sub) + '</div>' +
        '<div class="session-ses">' + escHtml(item.ses) + '</div>' +
      '</div>' +
      '<span class="label-badge ' + badgeClass + '">' + badgeText + '</span>';
    sb.appendChild(div);
  }
  scrollSidebarToActive();
}

function scrollSidebarToActive() {
  const el = document.querySelector('.session-item.current');
  if (el) el.scrollIntoView({block: 'nearest'});
}

// ── Case display ─────────────────────────────────────────────────────────────
function showCase(fi) {
  if (fi < 0 || fi >= filtered.length) return;
  currentIdx = fi;

  const item  = manifest[filtered[fi]];
  const entry = labels[item.key] || {T1w:'', ANNOT:'', comment:''};

  // Image
  const img = document.getElementById('qc-image');
  const ph  = document.getElementById('img-placeholder');
  img.style.display = 'block';
  ph.style.display  = 'none';
  // Cache-bust so reloading after regeneration works
  img.src = item.snap + '?v=' + Date.now();

  // Header
  document.getElementById('nav-counter').textContent =
    (fi + 1) + ' / ' + filtered.length;
  document.getElementById('case-key').textContent = item.key;

  // Availability tags
  const tagDefs = [
    ['has_t1', 'T1'],
    ['has_annot', 'ANNOT']
  ];
  document.getElementById('avail-tags').innerHTML = tagDefs.map(([k, n]) =>
    '<span class="avail-tag ' + (item[k] ? 'avail-yes' : 'avail-no') + '">' + n + '</span>'
  ).join('');

  // Comment field
  document.getElementById('comment-input').value = entry.comment || '';

  // Highlight active buttons per modality
  refreshButtons(item.key);

  // Sidebar highlight
  document.querySelectorAll('.session-item').forEach(el => {
    el.classList.toggle('current', parseInt(el.dataset.fi) === fi);
  });
  scrollSidebarToActive();
}

function clearViewer() {
  document.getElementById('qc-image').style.display = 'none';
  const ph = document.getElementById('img-placeholder');
  ph.style.display  = 'block';
  ph.textContent    = 'No sessions match this filter.';
  document.getElementById('nav-counter').textContent = '0 / 0';
  document.getElementById('case-key').textContent    = '';
  document.getElementById('avail-tags').innerHTML    = '';
}

// ── Labelling ────────────────────────────────────────────────────────────────
function emptyEntry() {
  return {T1w:'', ANNOT:'', comment:''};
}

function refreshButtons(key) {
  const e = labels[key] || emptyEntry();
  document.querySelectorAll('.mod-row').forEach(row => {
    const mod = row.dataset.mod;
    row.querySelectorAll('.qc-btn').forEach(btn => {
      btn.classList.toggle('selected', btn.dataset.val === e[mod]);
    });
  });
}

function setLabel(mod, val) {
  if (filtered.length === 0) return;
  const item = manifest[filtered[currentIdx]];
  if (!labels[item.key]) labels[item.key] = emptyEntry();
  labels[item.key][mod] = val;
  saveLabels({[item.key]: labels[item.key]});
  refreshButtons(item.key);
  updateProgress();
  renderSidebar();
  // Auto-advance once all 4 modalities are labeled
  if (currentFilter === 'all' && isFullyLabeled(item.key)) {
    const next = nextUnlabeled(currentIdx);
    if (next !== null) showCase(next);
  }
}

function setAllLabels(val) {
  if (filtered.length === 0) return;
  const item = manifest[filtered[currentIdx]];
  if (!labels[item.key]) labels[item.key] = emptyEntry();
  MODALITIES.forEach(m => { labels[item.key][m] = val; });
  saveLabels({[item.key]: labels[item.key]});
  refreshButtons(item.key);
  updateProgress();
  renderSidebar();
  if (currentFilter === 'all') {
    const next = nextUnlabeled(currentIdx);
    if (next !== null) showCase(next);
  }
}

function clearLabels() {
  if (filtered.length === 0) return;
  const item = manifest[filtered[currentIdx]];
  labels[item.key] = emptyEntry();
  saveLabels({[item.key]: labels[item.key]});
  refreshButtons(item.key);
  updateProgress();
  renderSidebar();
}

function nextUnlabeled(startFi) {
  for (let fi = startFi + 1; fi < filtered.length; fi++) {
    if (!isFullyLabeled(manifest[filtered[fi]].key)) return fi;
  }
  return null;
}

function scheduleCommentSave() {
  clearTimeout(commentTimer);
  commentTimer = setTimeout(() => {
    if (filtered.length === 0) return;
    const item = manifest[filtered[currentIdx]];
    if (!labels[item.key]) labels[item.key] = emptyEntry();
    labels[item.key].comment = document.getElementById('comment-input').value;
    saveLabels({[item.key]: labels[item.key]});
  }, 800);
}

// ── Navigation ───────────────────────────────────────────────────────────────
function navigate(dir) {
  const next = currentIdx + dir;
  if (next >= 0 && next < filtered.length) showCase(next);
}

// ── Progress ─────────────────────────────────────────────────────────────────
function updateProgress() {
  const total   = manifest.length;
  const labeled = manifest.filter(item => isFullyLabeled(item.key)).length;
  const pct     = total > 0 ? (labeled / total * 100).toFixed(1) : 0;
  document.getElementById('progress-bar').style.width = pct + '%';
  document.getElementById('progress-text').textContent =
    labeled + ' / ' + total + ' labeled (' + pct + '%)';
}

// ── API ──────────────────────────────────────────────────────────────────────
async function saveLabels(partial) {
  try {
    await fetch('/api/labels', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(partial)
    });
  } catch (e) {
    // Fallback to localStorage
    console.warn('Server save failed, using localStorage:', e);
    localStorage.setItem('mri_qc_labels', JSON.stringify(labels));
  }
}

// ── Export CSV ───────────────────────────────────────────────────────────────
function exportCSV() {
  const header = ['key','sub','ses','T1w','ANNOT','comment',
                  'has_t1','has_annot'];
  const rows   = [header];
  for (const item of manifest) {
    const e = labels[item.key] || emptyEntry();
    rows.push([
      item.key, item.sub, item.ses,
      e.T1w || '', e.ANNOT || '',
      (e.comment || '').replace(/"/g, '""'),
      item.has_t1    ? 1 : 0,
      item.has_annot ? 1 : 0,
    ]);
  }
  const csv  = rows.map(r => r.map(c => '"' + c + '"').join(',')).join('\\n');
  const a    = document.createElement('a');
  a.href     = 'data:text/csv;charset=utf-8,' + encodeURIComponent(csv);
  a.download = 'qc_labels_' + new Date().toISOString().slice(0, 10) + '.csv';
  a.click();
}

// ── Keyboard shortcuts ────────────────────────────────────────────────────────
document.addEventListener('keydown', e => {
  if (document.activeElement.id === 'comment-input') return;
  if (e.key === 'ArrowLeft'  || e.key === 'ArrowUp')    navigate(-1);
  if (e.key === 'ArrowRight' || e.key === 'ArrowDown')  navigate(+1);
  if (e.key === '1') setAllLabels('1');
  if (e.key === '2') setAllLabels('0');
  if (e.key === '3') setAllLabels('-1');
});

// ── Image size toggle ────────────────────────────────────────────────────────
let fitMode = false;

function toggleFitMode() {
  fitMode = !fitMode;
  document.getElementById('img-wrap').classList.toggle('fit-page', fitMode);
  const btn = document.getElementById('fit-toggle');
  btn.innerHTML = fitMode ? '&#8597; Full size' : '&#8597; Fit page';
  btn.classList.toggle('active', fitMode);
}

// ── Utility ───────────────────────────────────────────────────────────────────
function escHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// ── Start ─────────────────────────────────────────────────────────────────────
init();
</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# Argument parser + entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        prog="mri_qc_tool.py",
        description="MRI & segmentation quality control – snapshot generator + interactive viewer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            subcommands:
              generate   Generate PNG snapshots and manifest.json from BIDS data
              serve      Start the interactive web-based QC viewer
              run        Generate snapshots then immediately start the viewer

            examples:
              python3 mri_qc_tool.py generate \\
                  --cohort data_QC_2024_07-12.csv \\
                  --bids-dir /mnt/raid3/Database_BIDS \\
                  --output-dir ./qc_output_2024

              python3 mri_qc_tool.py serve --output-dir ./qc_output_2024

              python3 mri_qc_tool.py run \\
                  --cohort data_QC_2024_07-12.csv \\
                  --bids-dir /mnt/raid3/Database_BIDS
        """),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # shared output-dir/generate options added explicitly per subparser to
    # avoid argparse conflicts when both sets of args are merged in 'run'
    def add_output(p):
        p.add_argument("--output-dir", default="./qc_output",
                       help="Output directory [%(default)s]")

    def add_generate(p):
        p.add_argument("--cohort",         required=True,
                       help="CSV file with mr.folder and mr.date columns")
        p.add_argument("--bids-dir",       required=True,
                       help="Root BIDS directory")
        p.add_argument("--lstai-version",  default="lst-ai-v1.1.0",
                       help="LST-AI derivatives folder name [%(default)s]")
        p.add_argument("--slices", nargs="+",
                       default=["0.20","0.30","0.40","0.55","0.70"],
                       metavar="FRAC",
                       help="Axial slice fractions [%(default)s]")
        p.add_argument("--annot-alpha", type=float, default=ANNOT_ALPHA,
                       help="ANNOT overlay opacity [%(default)s]")
        p.add_argument("--force", action="store_true",
                       help="Regenerate even when a PNG already exists")

    def add_serve(p):
        p.add_argument("--port",       type=int, default=8766,
                       help="HTTP port [%(default)s]")
        p.add_argument("--no-browser", action="store_true",
                       help="Do not open a browser tab automatically")

    gen = sub.add_parser("generate", help="Generate QC PNG images and manifest.json")
    add_output(gen)
    add_generate(gen)

    srv = sub.add_parser("serve", help="Start interactive QC viewer")
    add_output(srv)
    add_serve(srv)

    run = sub.add_parser("run", help="Generate images then start the viewer")
    add_output(run)
    add_generate(run)
    add_serve(run)

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command in ("generate", "run"):
        cmd_generate(args)
    if args.command in ("serve", "run"):
        cmd_serve(args)


if __name__ == "__main__":
    main()
