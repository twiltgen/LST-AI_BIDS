#!/usr/bin/env python3
"""
LST-AI Quality Control Tool
===========================

Generates multi-panel QC snapshots of the LST-AI lesion segmentation and serves
an interactive web-based viewer in which every session is graded.

Each snapshot shows one row per image and one column per axial slice:
  Row 1: T1w
  Row 2: FLAIR
  Row 3: FLAIR + binary LST-AI lesion mask
All images are in MNI space, where LST-AI segments the lesions, so T1w, FLAIR
and mask are co-registered and every session is shown at the same anatomical
positions.

Usage
-----
  # 1. Generate PNG snapshots, manifest and viewer
  python LST-AI_qc_tool.py generate --bids-dir /path/to/BIDS --output-dir ./qc_output

  # 2. Start the interactive viewer
  python LST-AI_qc_tool.py serve --output-dir ./qc_output

  # 3. Generate + serve in one step
  python LST-AI_qc_tool.py run --bids-dir /path/to/BIDS --output-dir ./qc_output

Without --cohort, all sessions with an LST-AI lesion mask are included.

Required Python packages
------------------------
  pip install nibabel numpy matplotlib pandas

Input files (kept by run_lst_ai.py unless --remove_temp is set)
----------------------------------------------------------------
  <bids-dir>/derivatives/<lstai-version>/sub-<ID>/[ses-<SES>/]temp/
      sub-<ID>[_ses-<SES>]_space-mni_T1w.nii.gz
      sub-<ID>[_ses-<SES>]_space-mni_FLAIR.nii.gz
      sub-<ID>[_ses-<SES>]_space-mni_seg-lst.nii.gz

Cohort CSV (optional)
---------------------
  subject column: mr.folder / subject / sub / participant_id
  session column: mr.date / session / ses / date (optional)
                  dates (YYYY-MM-DD, YYYY/MM/DD) are converted to YYYYMMDD
"""

import argparse
import json
import re
import sys
import shutil
import textwrap
import threading
import urllib.parse
import webbrowser
from datetime import datetime
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

# The derivatives folder name (lst-ai-v<version>) is defined once in source/utils.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "source"))
from utils import DERIVATIVES_NAME  # noqa: E402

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
# Axial slice positions as fractions of the z-axis. In the LST-AI MNI template
# they lie at z = -30, -10, +9, +28, +47 and +66 mm (pons/cerebellum up to the
# high convexity).
SLICE_FRACTIONS    = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75]
ROW_TITLES         = ["T1w", "FLAIR", "FLAIR + lesion mask"]
MASK_ALPHA         = 0.6
MASK_RGB           = (0.8, 1.0, 0.0)   # neon chartreuse-yellow (#CCFF00)
DISPLAY_PERCENTILE = 99.5    # upper display limit (percentile of positive voxels)
FIG_DPI            = 150
FIG_COL_WIDTH      = 3.5     # inches per column; row height follows the crop aspect
FIG_HEADER         = 0.9     # inches above the panels for case ID and slice positions
CROP_PAD           = 8       # voxel margin around the head
CROP_THR           = 0.01    # signal threshold on the normalised [0, 1] scale

MASK_PATTERN = re.compile(
    r"^sub-([a-zA-Z0-9]+)(?:_ses-([a-zA-Z0-9]+))?_space-FLAIR_label-lesion_mask\.nii\.gz$")

# ---------------------------------------------------------------------------
# Image processing helpers
# ---------------------------------------------------------------------------

def load_volume(path):
    """Load a NIfTI file in RAS+ orientation; return (voxel data as float32, affine)."""
    img = nib.as_closest_canonical(nib.load(str(path)))
    return img.get_fdata(dtype=np.float32), img.affine


def normalise(data, percentile=DISPLAY_PERCENTILE):
    """Scale intensities to [0, 1], clipping at the given percentile of positive voxels."""
    vol = np.clip(data, 0.0, None)
    pos = vol[vol > 0]
    if pos.size == 0:
        return vol
    vmax = float(np.percentile(pos, percentile))
    if vmax <= 0:
        return vol
    return np.clip(vol / vmax, 0.0, 1.0)


def slice_index(n, fraction):
    """Index of the slice at the given fraction of an axis with n slices."""
    return max(0, min(int(np.ceil(fraction * (n - 1))), n - 1))


def crop_box(volumes, z_indices):
    """Return the 2-D box (x0, x1, y0, y1) covering all signal in the given axial
    slices of all volumes, plus a small margin, to minimise black background."""
    nx, ny = volumes[0].shape[:2]
    signal = np.zeros((nx, ny), dtype=bool)
    for vol in volumes:
        for z in z_indices:
            signal |= vol[:, :, z] > CROP_THR
    if not signal.any():
        return 0, nx - 1, 0, ny - 1
    xs, ys = np.where(signal)
    return (max(0, int(xs.min()) - CROP_PAD), min(nx - 1, int(xs.max()) + CROP_PAD),
            max(0, int(ys.min()) - CROP_PAD), min(ny - 1, int(ys.max()) + CROP_PAD))


def mask_to_rgba(mask_slice, alpha):
    """Colour the voxels of a binary mask slice; all other voxels stay transparent."""
    rgba = np.zeros((*mask_slice.shape, 4), dtype=np.float32)
    rgba[mask_slice > 0.5] = (*MASK_RGB, alpha)
    return rgba


# ---------------------------------------------------------------------------
# Sessions and input files
# ---------------------------------------------------------------------------

def session_stub(sub, ses):
    """Return the BIDS file prefix and folder parts of a session (sessions are optional)."""
    if ses:
        return f"sub-{sub}_ses-{ses}", [f"sub-{sub}", f"ses-{ses}"]
    return f"sub-{sub}", [f"sub-{sub}"]


def input_paths(sub, ses, bids_dir, lstai_ver):
    """Return the paths of the MNI-space images in the temp folder of a session."""
    stub, parts = session_stub(sub, ses)
    temp = Path(bids_dir, "derivatives", lstai_ver, *parts, "temp")
    return {
        "T1w":   temp / f"{stub}_space-mni_T1w.nii.gz",
        "FLAIR": temp / f"{stub}_space-mni_FLAIR.nii.gz",
        "mask":  temp / f"{stub}_space-mni_seg-lst.nii.gz",
    }


# ---------------------------------------------------------------------------
# Per-case image generation
# ---------------------------------------------------------------------------

def generate_case_image(sub, ses, bids_dir, lstai_ver, output_path,
                        slices=SLICE_FRACTIONS, mask_alpha=MASK_ALPHA):
    """Generate the multi-panel QC PNG of one session.

    Raises FileNotFoundError if one of the input images is missing.
    """
    paths = input_paths(sub, ses, bids_dir, lstai_ver)
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} not found in {paths['mask'].parent}")

    # --- Load volumes -------------------------------------------------------
    t1, affine = load_volume(paths["T1w"])
    flair, _   = load_volume(paths["FLAIR"])
    mask, _    = load_volume(paths["mask"])
    if not (t1.shape == flair.shape == mask.shape):
        raise ValueError(f"image shapes differ: T1w {t1.shape}, FLAIR {flair.shape}, "
                         f"mask {mask.shape}")
    t1, flair = normalise(t1), normalise(flair)

    # --- Slices and crop (shared by all panels, so they correspond) --------
    z_indices = [slice_index(t1.shape[2], frac) for frac in slices]
    z_mm      = [nib.affines.apply_affine(affine, [0, 0, z])[2] for z in z_indices]
    x0, x1, y0, y1 = crop_box([t1, flair], z_indices)
    crop = (slice(x0, x1 + 1), slice(y0, y1 + 1))

    vx, vy = nib.affines.voxel_sizes(affine)[:2]
    aspect = vy / vx    # keeps anatomical proportions for anisotropic voxels

    # --- Build figure -------------------------------------------------------
    # Layout: one row per image (ROW_TITLES) x one column per slice
    n_rows, n_cols = len(ROW_TITLES), len(slices)
    panel_h = FIG_COL_WIDTH * ((y1 - y0 + 1) * vy) / ((x1 - x0 + 1) * vx)
    fig_w   = FIG_COL_WIDTH * n_cols
    fig_h   = panel_h * n_rows + FIG_HEADER
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    try:
        fig.patch.set_facecolor("black")
        plt.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0 - FIG_HEADER / fig_h,
                            wspace=0.02, hspace=0.02)

        # Each tuple: (background volume, show lesion mask)
        rows = [(t1, False), (flair, False), (flair, True)]
        for ri, (vol, with_mask) in enumerate(rows):
            for ci, z in enumerate(z_indices):
                ax = axes[ri, ci]
                ax.set_facecolor("black")
                ax.axis("off")
                ax.imshow(vol[:, :, z][crop].T, cmap="gray", origin="lower", aspect=aspect,
                          vmin=0.0, vmax=1.0, interpolation="bilinear")
                if with_mask:
                    overlay = mask_to_rgba(mask[:, :, z][crop], mask_alpha)
                    ax.imshow(overlay.transpose(1, 0, 2), origin="lower", aspect=aspect,
                              interpolation="nearest")

        # Column headers: z coordinate of the axial slice
        for ci, z in enumerate(z_mm):
            axes[0, ci].set_title(f"z = {z:+.0f} mm", color="white",
                                  fontsize=14, fontweight="bold", pad=4)

        # Row labels: image name as text overlay in the first column
        for ri, title in enumerate(ROW_TITLES):
            axes[ri, 0].text(
                0.02, 0.97, title,
                transform=axes[ri, 0].transAxes,
                color="white", fontsize=14, fontweight="bold",
                va="top", ha="left",
                bbox=dict(facecolor="black", alpha=0.6, pad=2, linewidth=0),
            )

        # Case identifier: top-left of the header strip
        stub, _ = session_stub(sub, ses)
        fig.text(0.005, 1.0 - 0.08 / fig_h, stub.replace("_", "  "),
                 color="yellow", fontsize=20, fontweight="bold", va="top", ha="left")

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), dpi=FIG_DPI, facecolor="black", edgecolor="none")
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Session lists: cohort CSV or all segmented sessions
# ---------------------------------------------------------------------------

def strip_prefix(value, prefix):
    value = str(value).strip()
    return value[len(prefix):] if value.startswith(prefix) else value


def parse_session(raw):
    """Convert a date or session string to a BIDS session label (without 'ses-')."""
    s = strip_prefix(raw, "ses-")
    for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y%m%d")
        except ValueError:
            pass
    return s   # YYYYMMDD, M00, M24, ... are used as they are


def read_cohort(csv_path):
    """Return a list of {'sub': ..., 'ses': ...} dicts from the cohort CSV.

    Accepts column names: mr.folder / subject / sub / participant_id
                          mr.date  / session / ses / date (optional)
    """
    # read as text, so IDs like 001 keep their leading zeros
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    col_lower = {c.lower(): c for c in df.columns}

    def find_col(*candidates):
        return next((col_lower[c] for c in candidates if c in col_lower), None)

    sub_col = find_col("mr.folder", "subject", "sub", "participant_id")
    ses_col = find_col("mr.date", "session", "ses", "date")
    if sub_col is None:
        raise ValueError("Cannot find a subject column (mr.folder, subject, sub, "
                         f"participant_id) in {list(df.columns)}")

    cases = []
    for _, row in df.iterrows():
        sub = strip_prefix(row[sub_col], "sub-")
        ses = parse_session(row[ses_col]) if ses_col else ""
        if sub:
            cases.append({"sub": sub, "ses": ses})
    return cases


def find_sessions(deriv_dir):
    """Return all sessions with an LST-AI lesion mask in the derivatives folder."""
    cases = []
    for path in sorted(Path(deriv_dir).rglob("*_space-FLAIR_label-lesion_mask.nii.gz")):
        match = MASK_PATTERN.match(path.name)
        if match:
            cases.append({"sub": match.group(1), "ses": match.group(2) or ""})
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
    deriv_dir  = Path(args.bids_dir, "derivatives", args.lstai_version)
    if not deriv_dir.is_dir():
        sys.exit(f"[ERROR] LST-AI derivatives folder not found: {deriv_dir}")
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"[generate] Cohort     : {args.cohort or 'all sessions with a lesion mask'}")
    print(f"[generate] Derivatives: {deriv_dir}")
    print(f"[generate] Output dir : {output_dir}")

    cases = read_cohort(args.cohort) if args.cohort else find_sessions(deriv_dir)
    print(f"[generate] Sessions   : {len(cases)}")

    # Initialise label file if it does not yet exist (existing grades are kept)
    labels_path = output_dir / "qc_labels.json"
    if not labels_path.exists():
        labels_path.write_text("{}", encoding="utf-8")

    manifest = []
    n_ok = n_cached = n_skip = n_err = 0

    for i, case in enumerate(cases, 1):
        sub, ses = case["sub"], case["ses"]
        key, _   = session_stub(sub, ses)
        out_png  = img_dir / f"{key}.png"

        print(f"  [{i:>4}/{len(cases)}] {key}", end="", flush=True)

        # Re-use cached PNG unless --force was passed
        if out_png.exists() and not args.force:
            print("  (cached)")
            n_cached += 1
        else:
            try:
                generate_case_image(
                    sub=sub, ses=ses,
                    bids_dir=args.bids_dir,
                    lstai_ver=args.lstai_version,
                    output_path=out_png,
                    slices=args.slices,
                    mask_alpha=args.mask_alpha,
                )
                print("  OK")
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
            "key":  key,
            "sub":  sub,
            "ses":  ses,
            "snap": f"images/{key}.png",
        })

    # Save manifest
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Write HTML viewer
    _write_html_viewer(output_dir)

    print(f"\n[generate] Done  -  {n_ok} generated, {n_cached} cached, "
          f"{n_skip} skipped, {n_err} errors")
    if n_skip:
        print("[generate] Skipped sessions have no MNI-space images in their temp folder. "
              "These are only kept when run_lst_ai.py runs without --remove_temp.")
    print(f"[generate] Manifest : {manifest_path}")
    print(f"[generate] Viewer   : {output_dir / 'index.html'}")
    print(f"\nTo start the viewer:\n"
          f"  python {sys.argv[0]} serve --output-dir {output_dir}\n")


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

    server          = HTTPServer((args.host, args.port), QCHandler)
    server.root     = output_dir
    server._save_count = 0

    host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0", "") else args.host
    url  = f"http://{host}:{args.port}"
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
<title>LST-AI QC Viewer</title>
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

  <div id="panel-title">LST-AI QC Viewer</div>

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
    <div class="mod-row" data-mod="FLAIR">
      <span class="mod-label">FLAIR</span>
      <button class="qc-btn btn-good"   data-val="1"  onclick="setLabel('FLAIR','1')">Good</button>
      <button class="qc-btn btn-bad"    data-val="0"  onclick="setLabel('FLAIR','0')">Bad</button>
      <button class="qc-btn btn-unsure" data-val="-1" onclick="setLabel('FLAIR','-1')">Unsure</button>
    </div>
    <div class="mod-row" data-mod="Lesion">
      <span class="mod-label">Lesion</span>
      <button class="qc-btn btn-good"   data-val="1"  onclick="setLabel('Lesion','1')">Good</button>
      <button class="qc-btn btn-bad"    data-val="0"  onclick="setLabel('Lesion','0')">Bad</button>
      <button class="qc-btn btn-unsure" data-val="-1" onclick="setLabel('Lesion','-1')">Unsure</button>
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
const MODALITIES  = ['T1w', 'FLAIR', 'Lesion'];
let manifest      = [];   // full list from manifest.json
let labels        = {};   // key -> {T1w, FLAIR, Lesion, comment}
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
    // One grade per modality plus a comment for every session
    for (const item of manifest) {
      const v = raw[item.key] || {};
      const e = emptyEntry();
      MODALITIES.forEach(m => { e[m] = v[m] || ''; });
      e.comment = v.comment || '';
      labels[item.key] = e;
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
  const entry = labels[item.key] || emptyEntry();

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
}

// ── Labelling ────────────────────────────────────────────────────────────────
function emptyEntry() {
  const e = {comment: ''};
  MODALITIES.forEach(m => { e[m] = ''; });
  return e;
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
  // Auto-advance once all modalities are labeled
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
    localStorage.setItem('lstai_qc_labels', JSON.stringify(labels));
  }
}

// ── Export CSV ───────────────────────────────────────────────────────────────
function exportCSV() {
  const header = ['key', 'sub', 'ses', ...MODALITIES, 'comment'];
  const rows   = [header];
  for (const item of manifest) {
    const e = labels[item.key] || emptyEntry();
    rows.push([
      item.key, item.sub, item.ses,
      ...MODALITIES.map(m => e[m] || ''),
      (e.comment || '').replace(/"/g, '""'),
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
        prog=Path(__file__).name,
        description="LST-AI lesion segmentation quality control - snapshot generator + interactive viewer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            subcommands:
              generate   Generate PNG snapshots and manifest.json from BIDS data
              serve      Start the interactive web-based QC viewer
              run        Generate snapshots then immediately start the viewer

            examples:
              python3 LST-AI_qc_tool.py generate \\
                  --bids-dir /path/to/BIDS \\
                  --output-dir ./qc_output

              python3 LST-AI_qc_tool.py serve --output-dir ./qc_output

              python3 LST-AI_qc_tool.py run \\
                  --cohort cohort.csv \\
                  --bids-dir /path/to/BIDS
        """),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # shared output-dir/generate options added explicitly per subparser to
    # avoid argparse conflicts when both sets of args are merged in 'run'
    def add_output(p):
        p.add_argument("--output-dir", default="./qc_output",
                       help="Output directory [%(default)s]")

    def add_generate(p):
        p.add_argument("--bids-dir",       required=True,
                       help="Root BIDS directory")
        p.add_argument("--cohort",         default=None,
                       help="CSV file with subject and session columns "
                            "[all sessions with a lesion mask]")
        p.add_argument("--lstai-version",  default=DERIVATIVES_NAME,
                       help="LST-AI derivatives folder name [%(default)s]")
        p.add_argument("--slices", nargs="+", type=float,
                       default=SLICE_FRACTIONS, metavar="FRAC",
                       help="Axial slice positions as fractions of the z-axis [%(default)s]")
        p.add_argument("--mask-alpha", type=float, default=MASK_ALPHA,
                       help="Lesion mask overlay opacity [%(default)s]")
        p.add_argument("--force", action="store_true",
                       help="Regenerate even when a PNG already exists")

    def add_serve(p):
        p.add_argument("--port",       type=int, default=8766,
                       help="HTTP port [%(default)s]")
        p.add_argument("--host",       default="127.0.0.1",
                       help="Address the server listens on; use 0.0.0.0 to allow "
                            "access from other machines [%(default)s]")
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
