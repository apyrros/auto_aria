"""Standalone subtraction pipeline for browser-uploaded inputs.

Designed for the public `/upload` endpoint — no PACS, no patient
state, no baselines.json. Accepts paths to four NIfTIs (baseline +
current per modality; SWI optional) and runs the same registration /
intensity-match / high-pass / subtract / abnormality-score sequence
used by the PACS-integrated worker.

Returns a single dict describing all artifacts written under
``out_dir``, ready to be JSON-serialized and shown to the user.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import Dict, Optional

import SimpleITK as sitk

from registration import register_to_current_grid
from subtraction import (
    compute_abnormality_metrics,
    emit_registration_quality_png,
    emit_subtraction_pngs,
    subtract,
    write_nifti,
)

log = logging.getLogger("auto_aria.upload")


def _read_as_sitk(src_path: Path) -> sitk.Image:
    """Accept either a single NIfTI (.nii / .nii.gz) or a zipped DICOM
    directory. For DICOM zips we extract to a temp dir and read the
    largest series we find."""
    p = Path(src_path)
    if p.suffix.lower() == ".gz" and p.stem.lower().endswith(".nii"):
        return sitk.ReadImage(str(p))
    if p.suffix.lower() == ".nii":
        return sitk.ReadImage(str(p))
    if p.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="aria_upload_"))
        with zipfile.ZipFile(p) as zf:
            zf.extractall(tmp)
        try:
            reader = sitk.ImageSeriesReader()
            best_count, best_img = 0, None
            for cand in [tmp] + [d for d in tmp.rglob("*") if d.is_dir()]:
                ids = reader.GetGDCMSeriesIDs(str(cand))
                for sid in ids:
                    fns = reader.GetGDCMSeriesFileNames(str(cand), sid)
                    if len(fns) > best_count:
                        best_count = len(fns)
                        reader.SetFileNames(fns)
                        best_img = reader.Execute()
            if best_img is None:
                raise RuntimeError("no DICOM series found inside the zip")
            return best_img
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    raise RuntimeError(
        f"unsupported file type: {p.name} (need .nii / .nii.gz / .zip)")


def process_uploaded_pair(baseline_path: Path,
                            current_path:  Path,
                            modality:      str,
                            out_dir:       Path,
                            baseline_date: str = "baseline",
                            current_date:  str = "current",
                            ) -> Dict:
    """Run the full subtraction pipeline on a single (baseline, current)
    pair for one modality. Returns a dict with paths + metrics.

    ``modality`` is ``"flair"`` or ``"swi"``; the latter triggers the
    sign-flip + magnitude coercion downstream."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("upload pipeline: modality=%s baseline=%s current=%s out=%s",
             modality, baseline_path, current_path, out_dir)
    baseline_img = _read_as_sitk(baseline_path)
    current_img  = _read_as_sitk(current_path)

    # SWI signed-zero-centered → magnitude
    if modality.startswith("swi"):
        from aria_pipeline import _coerce_swi_to_magnitude
        baseline_img = _coerce_swi_to_magnitude(baseline_img)
        current_img  = _coerce_swi_to_magnitude(current_img)

    reg_modality = "flair" if modality.startswith("flair") else "swi"
    reg = register_to_current_grid(current_img, baseline_img,
                                    modality=reg_modality)

    sub_base = reg.baseline_for_subtract or reg.resampled
    sub = subtract(reg.current_iso, sub_base,
                    invert_sign=(modality.startswith("swi")))

    derived = out_dir / f"derived_{reg_modality}.nii.gz"
    current_iso_path = out_dir / f"current_{reg_modality}.nii.gz"
    write_nifti(sub, derived)
    write_nifti(reg.current_iso, current_iso_path)

    pngs = emit_subtraction_pngs(
        sub, reg_modality,
        baseline_date=baseline_date, current_date=current_date,
        out_dir=out_dir, current=reg.current_iso,
    )
    rq_png = out_dir / f"registration_quality_{reg_modality}.png"
    emit_registration_quality_png(
        reg.current_iso, sub_base, rq_png, reg_modality,
    )

    metrics = compute_abnormality_metrics(
        sub, reg.current_iso, reg_modality, baseline=sub_base,
    )

    return {
        "modality":       reg_modality,
        "registration": {
            "method":      reg.method,
            "accepted":    reg.accepted,
            "final_mi":    reg.metrics.get("final_mi"),
            "elapsed_sec": round(reg.elapsed_sec, 1),
        },
        "abnormality":    metrics,
        "files": {
            "current_iso_nifti":  current_iso_path.name,
            "derived_nifti":      derived.name,
            "slices_png":         pngs["montage"],
            "overview_png":       pngs["projection"],
            "registration_png":   rq_png.name,
        },
    }


def new_job_dir(base: Path) -> Path:
    """Allocate a unique per-upload work directory."""
    base.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    out = base / f"upload_{job_id}"
    out.mkdir(parents=True, exist_ok=False)
    return out
