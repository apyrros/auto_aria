#!/usr/bin/env python3
"""Flask dashboard for auto_aria — ARIA monitoring subtraction worker.

Per study: shows the baseline reference, registration quality, FLAIR
and SWI subtraction MIPs + 3-slice montages, registration metric,
and a NiiVue link for the subtraction NIfTI.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from flask import (Flask, abort, jsonify, render_template, request,
                    send_from_directory)
from werkzeug.utils import secure_filename

from upload_pipeline import new_job_dir, process_uploaded_pair

# The PACS-integrated worker depends on an out-of-repo `shared/` package
# (Orthanc client, dashboard health endpoints, PACS deep-link builder)
# that the standalone /upload server does not need. Make these imports
# optional so the demo runs out of the box.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from shared.config import visage_link as _site_pacs_link
except ImportError:
    _site_pacs_link = None
try:
    from shared.health import register_health_endpoint, register_reports_api
except ImportError:
    def register_health_endpoint(app, name): pass
    def register_reports_api(app, json_dir): pass

# Operator-supplied PACS deep-link pattern, e.g.
#   PACS_LINK_PATTERN="https://my-pacs.example/viewstudy?acc={acc}"
# Leave unset and no PACS link is rendered. Never commit a real PACS URL.
import os as _os
PACS_LINK_PATTERN = _os.getenv("PACS_LINK_PATTERN", "")


def _pacs_link(acc: str) -> str:
    """Build a PACS deep-link for an accession. Prefers the out-of-repo
    site helper if present (matches the production deployment); falls
    back to the operator-supplied PACS_LINK_PATTERN; returns "" if
    neither is configured."""
    if not acc:
        return ""
    if _site_pacs_link is not None:
        try:
            return _site_pacs_link(acc) or ""
        except Exception:
            pass
    if PACS_LINK_PATTERN:
        try:
            return PACS_LINK_PATTERN.format(acc=acc)
        except Exception:
            return ""
    return ""


from config_aria import APP_DIR, JSON_DIR, NIFTI_DIR, VIS_DIR

UPLOAD_DIR = APP_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False
# Upload cap: 8 GB. Required for a baseline + current DICOM zip per
# modality; well under typical disk pressure on the server.
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024 * 1024

register_health_endpoint(app, "auto_aria")
register_reports_api(app, JSON_DIR)


def _load_all_reports() -> List[Dict[str, Any]]:
    """Load every report file (no date filter). Used for cohort-based
    percentile rank of abnormality metrics."""
    out: List[Dict[str, Any]] = []
    for jf in sorted(JSON_DIR.glob("*_aria_report.json"), reverse=True):
        try:
            out.append(json.loads(jf.read_text()))
        except Exception:
            continue
    return out


def _load_reports(date_str: str | None = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for jf in sorted(JSON_DIR.glob("*_aria_report.json"), reverse=True):
        try:
            r = json.loads(jf.read_text())
        except Exception:
            continue
        ts = r.get("generated_at", "")
        if date_str and not ts.startswith(date_str):
            continue
        acc = r.get("accession", "")
        r.setdefault("pacs_link", _pacs_link(acc))
        out.append(r)
    return out


# Cohort-relative percentile threshold for flagging ABNORMAL. A study's
# per-modality pct_overlap_above must be ≥ this percentile of the
# all-time cohort distribution to be flagged. Below this, the change is
# in line with the typical noise level of the pipeline.
_ABNORMAL_PERCENTILE_CUTOFF = 90.0
# Minimum cohort size before percentile-based flagging becomes
# meaningful. Until we have this many comparable studies, fall back to
# the absolute thresholds from the report (so the early dashboard isn't
# entirely silent).
_COHORT_MIN_FOR_PERCENTILE = 5


def _build_cohort_index() -> Dict[str, Dict[str, Any]]:
    """Scan every report on disk and build, per modality, a sorted list
    of pct_overlap_above values. Returns:
      {modality_key: {"values": [...], "n": N}}
    """
    by_mod: Dict[str, List[float]] = {"flair_3d": [], "swi_mag": []}
    for r in _load_all_reports():
        pm = r.get("per_modality") or {}
        for mod_key, mlist in by_mod.items():
            v = (pm.get(mod_key) or {}).get("abnormality") or {}
            x = v.get("pct_overlap_above")
            if isinstance(x, (int, float)):
                mlist.append(float(x))
    out: Dict[str, Dict[str, Any]] = {}
    for mod_key, vals in by_mod.items():
        vals.sort()
        out[mod_key] = {"values": vals, "n": len(vals)}
    return out


def _percentile_rank(value: float, sorted_values: List[float]) -> float:
    """Return the percentile (0–100) where ``value`` sits in
    ``sorted_values``. Uses fraction-below."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    import bisect
    idx = bisect.bisect_left(sorted_values, value)
    return 100.0 * idx / n


def _decorate_with_cohort(report: Dict[str, Any],
                            cohort: Dict[str, Dict[str, Any]]) -> None:
    """Annotate each per-modality abnormality dict with cohort rank +
    a cohort-aware 'abnormal' decision (overwrites the absolute-threshold
    flag). Skips silently for early-cohort runs."""
    pm = report.get("per_modality") or {}
    any_abnormal_cohort = False
    for mod_key, mod in pm.items():
        ab = (mod or {}).get("abnormality") or {}
        x = ab.get("pct_overlap_above")
        info = cohort.get(mod_key) or {}
        n = info.get("n", 0)
        if not isinstance(x, (int, float)) or n < _COHORT_MIN_FOR_PERCENTILE:
            continue
        rank = _percentile_rank(float(x), info["values"])
        ab["cohort_rank_pct"]   = round(rank, 1)
        ab["cohort_n"]          = n
        ab["cohort_cutoff_pct"] = _ABNORMAL_PERCENTILE_CUTOFF
        # Replace the absolute-threshold "abnormal" with the cohort
        # decision: only flag if this study's % overlap above is in the
        # top decile (10%) of all processed studies' distribution.
        ab["abnormal"] = bool(rank >= _ABNORMAL_PERCENTILE_CUTOFF)
        if ab["abnormal"]:
            any_abnormal_cohort = True
    report["__cohort_flagged"] = any_abnormal_cohort


def _classify(r: Dict[str, Any]) -> str:
    """Per-row badge color."""
    if r.get("is_baseline"):
        return "baseline"
    pm = r.get("per_modality") or {}
    statuses = {m.get("status") for m in pm.values()}
    if "subtraction_complete" in statuses:
        # ABNORMAL takes priority over registration warnings — that's
        # the radiologist's primary action signal.
        if any((m.get("abnormality") or {}).get("abnormal") is True
               for m in pm.values()
               if m.get("status") == "subtraction_complete"):
            return "abnormal"
        any_failed = any(
            (m.get("registration", {}) or {}).get("accepted") is False
            for m in pm.values() if m.get("status") == "subtraction_complete"
        )
        return "warn" if any_failed else "ok"
    if statuses == {"not_acquired"}:
        return "skip"
    if any(s in ("fetch_failed", "baseline_nifti_missing") for s in statuses):
        return "error"
    return "unknown"


@app.route("/")
def index():
    date_str = request.args.get("date") or datetime.now().strftime("%Y-%m-%d")
    reports = _load_reports(date_str)
    cohort = _build_cohort_index()
    cohort_size = sum(info.get("n", 0) for info in cohort.values())
    for r in reports:
        _decorate_with_cohort(r, cohort)
        r["__classification"] = _classify(r)
    return render_template("index.html",
                            reports=reports, date_str=date_str,
                            cohort_size=cohort_size,
                            cohort_cutoff=_ABNORMAL_PERCENTILE_CUTOFF,
                            cohort_min=_COHORT_MIN_FOR_PERCENTILE,
                            pacs_link_pattern=PACS_LINK_PATTERN)


@app.route("/visualization/<acc>/<path:fn>")
def visualization(acc: str, fn: str):
    base = VIS_DIR / acc
    safe = (base / fn).resolve()
    if not str(safe).startswith(str(base.resolve())):
        abort(403)
    if not safe.exists():
        abort(404)
    return send_from_directory(base, fn)


@app.route("/api/report/<acc>")
def api_report(acc: str):
    jf = JSON_DIR / f"{acc}_aria_report.json"
    if not jf.exists():
        abort(404)
    return jsonify(json.loads(jf.read_text()))


_MODALITY_KEY = {"flair": "flair_3d", "swi": "swi_mag"}


@app.route("/viewer/<acc>")
def viewer(acc: str):
    """NiiVue viewer for the subtraction NIfTI of choice
    (?modality=flair or ?modality=swi). Overlays the subtraction on the
    current-study volume so the radiologist reads from anatomic context."""
    modality = request.args.get("modality", "flair")
    if modality not in _MODALITY_KEY:
        abort(400)
    sub = VIS_DIR / acc / f"derived_{modality}.nii.gz"
    if not sub.exists():
        abort(404)
    return render_template("viewer.html", acc=acc, modality=modality)


@app.route("/current_nifti/<acc>/<modality>.nii.gz")
def current_nifti(acc: str, modality: str):
    """Serve the *registered* current-study NIfTI (1 mm iso, baseline
    space) so the viewer's anatomic background lines up voxel-for-voxel
    with the subtraction overlay. Falls back to the cached pre-
    registration NIfTI if a study was processed before this file was
    being written (older artifacts). The URL keeps the ``.nii.gz``
    extension — NiiVue infers loader type from the file extension and
    crashes if it's missing."""
    if modality not in _MODALITY_KEY:
        abort(400)
    registered = VIS_DIR / acc / f"current_{modality}.nii.gz"
    if registered.exists():
        return send_from_directory(registered.parent, registered.name)
    legacy = NIFTI_DIR / acc / f"{_MODALITY_KEY[modality]}.nii.gz"
    if legacy.exists():
        return send_from_directory(legacy.parent, legacy.name)
    abort(404)


# =============================================================================
# Standalone upload (no PACS) — public-facing entry point
# =============================================================================

_UPLOAD_KEYS = (
    ("flair", "flair_baseline", "flair_current"),
    ("swi",   "swi_baseline",   "swi_current"),
)


def _save_upload(file_storage, dest_dir: Path) -> Path:
    """Persist a Flask FileStorage to ``dest_dir`` using a safe name.
    Returns the saved Path."""
    name = secure_filename(file_storage.filename or "upload.bin")
    if not name:
        name = "upload.bin"
    out = dest_dir / name
    file_storage.save(str(out))
    return out


@app.route("/upload")
def upload_form():
    return render_template("upload.html")


@app.route("/upload/process", methods=["POST"])
def upload_process():
    """Run subtraction on the uploaded pair(s) in the current request
    process. Synchronous — caller waits for completion."""
    job_dir = new_job_dir(UPLOAD_DIR)
    inputs_dir = job_dir / "inputs"; inputs_dir.mkdir()

    baseline_date = (request.form.get("baseline_date") or "baseline").strip()
    current_date  = (request.form.get("current_date")  or "current").strip()

    results = []; errors = []
    for modality, key_b, key_c in _UPLOAD_KEYS:
        fb = request.files.get(key_b); fc = request.files.get(key_c)
        if not fb or not fc or not fb.filename or not fc.filename:
            if modality == "flair":
                errors.append("FLAIR baseline and current are both required.")
            continue
        try:
            bpath = _save_upload(fb, inputs_dir)
            cpath = _save_upload(fc, inputs_dir)
            r = process_uploaded_pair(bpath, cpath, modality, job_dir,
                                       baseline_date=baseline_date,
                                       current_date=current_date)
            results.append(r)
        except Exception as exc:
            app.logger.exception("upload %s failed", modality)
            errors.append(f"{modality.upper()}: {exc}")

    return render_template("upload_result.html",
                            job_id=job_dir.name, results=results, errors=errors)


@app.route("/upload/files/<job>/<path:fn>")
def upload_files(job: str, fn: str):
    base = (UPLOAD_DIR / job).resolve()
    if not str(base).startswith(str(UPLOAD_DIR.resolve())):
        abort(403)
    safe = (base / fn).resolve()
    if not str(safe).startswith(str(base)):
        abort(403)
    if not safe.exists():
        abort(404)
    return send_from_directory(base, fn)


@app.route("/upload/current_nifti/<job>/<modality>.nii.gz")
def upload_current_nifti(job: str, modality: str):
    """NiiVue background loader for an upload-job viewer. Must end in
    .nii.gz so NiiVue's extension parser recognizes the loader."""
    if modality not in ("flair", "swi"):
        abort(400)
    base = (UPLOAD_DIR / job).resolve()
    f = base / f"current_{modality}.nii.gz"
    if not f.exists() or not str(f.resolve()).startswith(str(UPLOAD_DIR.resolve())):
        abort(404)
    return send_from_directory(base, f.name)


@app.route("/upload/derived/<job>/derived_<modality>.nii.gz")
def upload_derived_nifti(job: str, modality: str):
    if modality not in ("flair", "swi"):
        abort(400)
    base = (UPLOAD_DIR / job).resolve()
    f = base / f"derived_{modality}.nii.gz"
    if not f.exists() or not str(f.resolve()).startswith(str(UPLOAD_DIR.resolve())):
        abort(404)
    return send_from_directory(base, f.name)


@app.route("/upload/viewer/<job>")
def upload_viewer(job: str):
    """Reuse the standard NiiVue viewer template; render with the
    upload-job's URLs."""
    modality = request.args.get("modality", "flair")
    if modality not in ("flair", "swi"):
        abort(400)
    base = UPLOAD_DIR / job
    if not (base / f"derived_{modality}.nii.gz").exists():
        abort(404)
    return render_template(
        "viewer.html", acc=job, modality=modality,
        _upload_mode=True,
        _bg_url=f"/upload/current_nifti/{job}/{modality}.nii.gz",
        _sub_url=f"/upload/derived/{job}/derived_{modality}.nii.gz",
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8521, debug=False)
