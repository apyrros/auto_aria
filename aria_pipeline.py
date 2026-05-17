"""
auto_aria — per-study orchestrator.

Public entry: ``process_aria_study(acc, study_uid, patient_id, study_date)``.

Reads the patient's baseline-map (per-modality) from baselines.json. For
each modality (FLAIR-3D, SWI-mag) available in the current study:

  - if no baseline of that modality is recorded for this patient,
    record the current study as the baseline for that modality and
    write a "baseline-only" entry to the report;
  - else, pull the baseline series + current series, register, subtract,
    emit dashboard artifacts (PNGs + NIfTI), and reference both source
    series in the per-study JSON report.

The function returns a dict that ``worker.py`` writes to
``json/{acc}_aria_report.json``.

Helpers for PACS queries:
  - query_aria_studies(...)         — list ARIA studies in a window
  - query_series_full(...)           — series-level query enriched with
                                        the tags we need for filtering
                                        (ImageType, MRAcquisitionType,
                                        SliceThickness, ScanningSequence,
                                        SequenceVariant, SequenceName,
                                        Manufacturer).

PACS interactions reuse the existing shared.orthanc_client toolkit so
the worker doesn't reinvent C-FIND.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import requests
import SimpleITK as sitk

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.orthanc_client import (
    execute_remote_query,
    pull_series_anonymized,
    _auth, _base, _cleanup_query,
)

from config_aria import (
    APPLY_BRAIN_MASK,
    ARIA_MODALITY,
    ARIA_TOKEN_REGEX,
    BASELINES_FILE,
    DICOM_DIR,
    FLAIR_WINDOW,
    JSON_DIR,
    NIFTI_DIR,
    QUERY_BACK_DAYS,
    SWI_WINDOW,
    VIS_DIR,
)
from series_select import select_aria_series
from registration import (
    register_rigid, register_to_current_grid, apply_to_current_grid,
    RegistrationResult,
)
from subtraction import (
    compute_abnormality_metrics,
    emit_registration_quality_png,
    emit_subtraction_pngs,
    subtract,
    write_nifti,
)

log = logging.getLogger("auto_aria.pipeline")


# =============================================================================
# PACS queries
# =============================================================================

# Extra DICOM tags we want on series-level queries (beyond the default set
# in shared.orthanc_client.query_series_metadata).
_ARIA_SERIES_TAGS = [
    "SeriesInstanceUID",
    "SeriesDescription",
    "Modality",
    "NumberOfSeriesRelatedInstances",
    "SeriesNumber",
    "ImageType",                    # magnitude vs phase, derived flags
    "MRAcquisitionType",            # "3D" vs "2D"
    "SliceThickness",
    "ScanningSequence",             # IR for FLAIR
    "SequenceVariant",              # SK for FLAIR
    "SequenceName",                 # pulse sequence name (vendor-specific)
    "Manufacturer",
    "ManufacturerModelName",
]


def query_aria_studies(start_yyyymmdd: str, end_yyyymmdd: str) -> List[Dict]:
    """Find MR studies whose StudyDescription contains the ARIA token in
    the given date range. Returns list of {study_uid, accession,
    patient_id, study_date, study_description}.
    """
    base = _base()
    auth = _auth()
    out: List[Dict] = []
    aria_re = re.compile(ARIA_TOKEN_REGEX, re.IGNORECASE)

    # Push a wildcard filter into PACS so we don't drag back every MR study
    # in the window. The remote node only matches when the field is non-
    # empty (an unfiltered ""-StudyDescription returned 0 answers on our
    # PACS even with hundreds of ARIA studies present). The client-side
    # regex below is the authoritative whole-word check.
    qid = execute_remote_query("Study", {
        "Modality": ARIA_MODALITY,
        "StudyDate": f"{start_yyyymmdd}-{end_yyyymmdd}",
        "StudyDescription": "*ARIA*",
        "AccessionNumber": "",
        "StudyInstanceUID": "",
        "PatientID": "",
    })
    if not qid:
        log.warning("aria study query returned no qid")
        return out
    try:
        resp = requests.get(f"{base}/queries/{qid}/answers", auth=auth, timeout=15)
        resp.raise_for_status()
        answers = resp.json() or []
        for aid in answers:
            try:
                r = requests.get(f"{base}/queries/{qid}/answers/{aid}/content?simplify",
                                  auth=auth, timeout=10)
                r.raise_for_status()
                tags = r.json()
                desc = tags.get("StudyDescription", "") or ""
                if not aria_re.search(desc):
                    continue
                out.append({
                    "study_uid":         tags.get("StudyInstanceUID", ""),
                    "accession":         tags.get("AccessionNumber", ""),
                    "patient_id":        tags.get("PatientID", ""),
                    "study_date":        tags.get("StudyDate", ""),
                    "study_description": desc,
                })
            except Exception:
                continue
    finally:
        _cleanup_query(qid)

    log.info("ARIA study query %s-%s: %d matches", start_yyyymmdd,
             end_yyyymmdd, len(out))
    return out


def query_studies_by_patient(patient_id: str) -> List[Dict]:
    """Find ALL MR studies for the patient (no date cap). Used to locate
    prior ARIA studies for baseline lookup."""
    base = _base()
    auth = _auth()
    out: List[Dict] = []
    aria_re = re.compile(ARIA_TOKEN_REGEX, re.IGNORECASE)

    qid = execute_remote_query("Study", {
        "Modality": ARIA_MODALITY,
        "PatientID": patient_id,
        "StudyDate": "",
        "StudyDescription": "",
        "AccessionNumber": "",
        "StudyInstanceUID": "",
    })
    if not qid:
        return out
    try:
        resp = requests.get(f"{base}/queries/{qid}/answers", auth=auth, timeout=15)
        resp.raise_for_status()
        for aid in resp.json() or []:
            try:
                r = requests.get(f"{base}/queries/{qid}/answers/{aid}/content?simplify",
                                  auth=auth, timeout=10)
                r.raise_for_status()
                tags = r.json()
                desc = tags.get("StudyDescription", "") or ""
                if not aria_re.search(desc):
                    continue
                out.append({
                    "study_uid":         tags.get("StudyInstanceUID", ""),
                    "accession":         tags.get("AccessionNumber", ""),
                    "patient_id":        tags.get("PatientID", ""),
                    "study_date":        tags.get("StudyDate", ""),
                    "study_description": desc,
                })
            except Exception:
                continue
    finally:
        _cleanup_query(qid)
    log.info("ARIA history for patient %s: %d studies", patient_id, len(out))
    return out


def query_series_full(study_uid: str) -> List[Dict]:
    """Series-level C-FIND enriched with the tags series_select.py
    needs. Returns the same dict shape series_select.py expects:
    description, modality, instance_count, slice_thickness_mm,
    series_number, image_type, mr_acquisition_type, scanning_sequence,
    sequence_variant, sequence_name, manufacturer."""
    base = _base()
    auth = _auth()
    out: List[Dict] = []

    query_payload = {"StudyInstanceUID": study_uid}
    for tag in _ARIA_SERIES_TAGS:
        query_payload[tag] = ""
    qid = execute_remote_query("Series", query_payload)
    if not qid:
        return out
    try:
        resp = requests.get(f"{base}/queries/{qid}/answers", auth=auth, timeout=15)
        resp.raise_for_status()
        for aid in resp.json() or []:
            try:
                r = requests.get(f"{base}/queries/{qid}/answers/{aid}/content?simplify",
                                  auth=auth, timeout=10)
                r.raise_for_status()
                tags = r.json()
                out.append({
                    "series_uid":              tags.get("SeriesInstanceUID", ""),
                    "description":             tags.get("SeriesDescription", "") or "",
                    "modality":                tags.get("Modality", "") or "",
                    "instance_count":          tags.get("NumberOfSeriesRelatedInstances", 0) or 0,
                    "series_number":           tags.get("SeriesNumber", 0) or 0,
                    "image_type":              tags.get("ImageType", "") or "",
                    "mr_acquisition_type":     tags.get("MRAcquisitionType", "") or "",
                    "slice_thickness_mm":      tags.get("SliceThickness"),
                    "scanning_sequence":       tags.get("ScanningSequence", "") or "",
                    "sequence_variant":        tags.get("SequenceVariant", "") or "",
                    "sequence_name":           tags.get("SequenceName", "") or "",
                    "manufacturer":            tags.get("Manufacturer", "") or "",
                    "manufacturer_model_name": tags.get("ManufacturerModelName", "") or "",
                })
            except Exception:
                continue
    finally:
        _cleanup_query(qid)
    return out


# =============================================================================
# Baseline-map persistence
# =============================================================================

def load_baselines() -> Dict[str, Dict[str, Dict]]:
    if not BASELINES_FILE.exists():
        return {}
    try:
        return json.loads(BASELINES_FILE.read_text() or "{}")
    except Exception:
        log.warning("baselines.json corrupt; starting fresh")
        return {}


def save_baselines(bm: Dict) -> None:
    BASELINES_FILE.write_text(json.dumps(bm, indent=2, default=str))


def record_baseline(patient_id: str, modality_key: str, *,
                     study_uid: str, study_date: str, accession: str,
                     series_uid: str, nifti_path: Path) -> None:
    bm = load_baselines()
    pt = bm.setdefault(patient_id, {})
    pt[modality_key] = {
        "study_uid":   study_uid,
        "accession":   accession,
        "study_date":  study_date,
        "series_uid":  series_uid,
        "nifti_path":  str(nifti_path),
    }
    save_baselines(bm)
    log.info("recorded baseline for pt=%s mod=%s study=%s acc=%s",
             patient_id, modality_key, study_uid, accession)


def get_baseline(patient_id: str, modality_key: str) -> Optional[Dict]:
    return load_baselines().get(patient_id, {}).get(modality_key)


# =============================================================================
# DICOM pull + NIfTI conversion
# =============================================================================

def pull_series(study_uid: str, series_uid: str, accession: str,
                ) -> Optional[Path]:
    """Pull a single series from PACS via shared.orthanc_client. Returns
    the local directory containing the DICOM files (or None on
    failure)."""
    dest = DICOM_DIR / accession / series_uid
    if dest.exists() and any(dest.rglob("*.dcm")):
        log.info("pull_series: cached at %s", dest)
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    path, _ = pull_series_anonymized(
        study_uid=study_uid, series_uid=series_uid,
        accession=accession, dest=dest, keep_in_orthanc=False,
    )
    if not path:
        log.warning("pull_series failed for series %s", series_uid)
        return None
    return path


def dicom_dir_to_sitk(dicom_dir: Path) -> Optional[sitk.Image]:
    """Read a DICOM series directory as a SimpleITK image."""
    try:
        reader = sitk.ImageSeriesReader()
        # Walk for the first directory that contains a series
        for cand in [dicom_dir] + [p for p in dicom_dir.rglob("*") if p.is_dir()]:
            ids = reader.GetGDCMSeriesIDs(str(cand))
            if not ids:
                continue
            best = max(ids, key=lambda i: len(reader.GetGDCMSeriesFileNames(str(cand), i)))
            fnames = reader.GetGDCMSeriesFileNames(str(cand), best)
            reader.SetFileNames(fnames)
            img = reader.Execute()
            log.info("dicom_dir_to_sitk: %d files from %s, shape=%s",
                     len(fnames), cand, img.GetSize())
            return img
        log.warning("no DICOM series found under %s", dicom_dir)
        return None
    except Exception as exc:
        log.warning("dicom_dir_to_sitk failed for %s: %s", dicom_dir, exc)
        return None


def cached_nifti_path(accession: str, modality_key: str) -> Path:
    return NIFTI_DIR / accession / f"{modality_key}.nii.gz"


def _coerce_swi_to_magnitude(img: sitk.Image) -> sitk.Image:
    """Some vendor-tagged SWI/SWAN series come back as signed
    zero-centered images (e.g. GE's processed `3D Ax SWAN` venous-BOLD
    output, or any DICOM rescale that shifts magnitudes about zero).
    True SWI magnitude is always ≥ 0; without coercing the sign
    convention downstream gets inverted and the subtraction display
    flips. Take ``abs()`` when the input is heavily signed (≥ 5% of
    foreground voxels < 0) so we always operate on a magnitude-like
    image. Log when we do this so it's auditable."""
    arr = sitk.GetArrayFromImage(img)
    nz = arr[arr != 0]
    if nz.size == 0:
        return img
    pct_neg = float(np.mean(nz < 0)) * 100
    if pct_neg < 5.0:
        return img
    log.warning("SWI input is signed (%.1f%% negative voxels); coercing "
                "to magnitude via abs() so the sign convention matches "
                "other studies", pct_neg)
    abs_arr = np.abs(arr).astype(arr.dtype)
    out = sitk.GetImageFromArray(abs_arr)
    out.CopyInformation(img)
    return out


def fetch_modality(study_uid: str, accession: str, series_dict: Dict,
                    modality_key: str) -> Optional[Tuple[sitk.Image, Path]]:
    """Pull series → convert to SimpleITK → cache as NIfTI. Returns
    (image, nifti_path). SWI inputs are coerced to magnitude (positive
    values) so vendor-specific signed variants don't invert the sign
    convention downstream."""
    nifti_path = cached_nifti_path(accession, modality_key)
    if nifti_path.exists():
        try:
            img = sitk.ReadImage(str(nifti_path))
            log.info("fetch_modality: NIfTI cache hit %s", nifti_path)
            if modality_key == "swi_mag":
                img = _coerce_swi_to_magnitude(img)
            return img, nifti_path
        except Exception:
            log.warning("cached NIfTI unreadable, re-pulling: %s", nifti_path)
    series_uid = series_dict["series_uid"]
    dcm_dir = pull_series(study_uid, series_uid, accession)
    if not dcm_dir:
        return None
    img = dicom_dir_to_sitk(dcm_dir)
    if img is None:
        return None
    nifti_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(nifti_path))
    log.info("fetch_modality: cached %s -> %s", modality_key, nifti_path)
    if modality_key == "swi_mag":
        img = _coerce_swi_to_magnitude(img)
    return img, nifti_path


# =============================================================================
# Brain mask (TotalSegmentator `total` task)
# =============================================================================

def brain_mask_from_baseline_flair(baseline_flair_nifti: Path,
                                     accession: str) -> Optional[sitk.Image]:
    """Run TotalSegmentator on the baseline FLAIR to get a brain mask.
    Cached per accession at vis_dir/brain_mask.nii.gz. Returns None on
    any failure (caller treats as "no mask" — non-fatal)."""
    mask_path = VIS_DIR / accession / "brain_mask.nii.gz"
    if mask_path.exists():
        try:
            return sitk.ReadImage(str(mask_path))
        except Exception:
            mask_path.unlink(missing_ok=True)

    if not APPLY_BRAIN_MASK:
        return None
    try:
        import subprocess
        out_dir = mask_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        # We only need the brain label (label id 90 in `total`); but TS
        # outputs the whole multi-label mask. Cheap on a brain MR.
        ts_mask = out_dir / "ts_total.nii.gz"
        import os
        ts_bin = os.getenv("TOTALSEGMENTATOR_BIN", "TotalSegmentator")
        cmd = [
            ts_bin,
            "-i", str(baseline_flair_nifti),
            "-o", str(ts_mask),
            "-ta", "total",
            "-ml", "-d", "gpu", "-ns", "4",
        ]
        log.info("TotalSegmentator total on baseline FLAIR for brain mask...")
        t0 = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            log.warning("TS total failed: %s", result.stderr[-500:])
            return None
        log.info("TS done in %.1fs", time.time() - t0)
        # Extract brain label (90 in `total` class_map)
        from totalsegmentator.map_to_binary import class_map
        brain_id = next((int(k) for k, v in class_map["total"].items()
                          if v == "brain"), None)
        if brain_id is None:
            log.warning("brain label not in TS total map")
            return None
        full = sitk.ReadImage(str(ts_mask))
        arr = sitk.GetArrayFromImage(full)
        brain_arr = (arr == brain_id).astype(np.uint8)
        brain_img = sitk.GetImageFromArray(brain_arr)
        brain_img.CopyInformation(full)
        sitk.WriteImage(brain_img, str(mask_path))
        log.info("brain mask written -> %s (%d voxels)", mask_path,
                 int(brain_arr.sum()))
        ts_mask.unlink(missing_ok=True)
        return brain_img
    except Exception as exc:
        log.warning("brain-mask extraction failed: %s", exc, exc_info=True)
        return None


# =============================================================================
# Driver
# =============================================================================

def _stub_baseline_report(acc: str, study_uid: str, patient_id: str,
                           study_date: str, picks: Dict,
                           recorded: List[str]) -> Dict:
    return {
        "accession":         acc,
        "study_uid":         study_uid,
        "patient_id":        patient_id,
        "study_date":        study_date,
        "is_baseline":       True,
        "baseline_modalities_recorded": recorded,
        "picks": {k: ({"series_uid": v["series_uid"],
                       "description": v["description"]} if v else None)
                  for k, v in picks.items()},
        "generated_at": datetime.now().isoformat(),
    }


def process_aria_study(acc: str, study_uid: str, patient_id: str,
                        study_date: str) -> Dict:
    """Process one ARIA study end-to-end and return a JSON-serializable
    report dict. Records baselines on the first eligible study per
    modality; subtracts against the recorded baseline thereafter."""
    if not patient_id:
        return {"accession": acc, "status": "error",
                "reason": "missing_patient_id"}

    log.info("=" * 60)
    log.info("ARIA process: acc=%s study=%s patient=%s date=%s",
             acc, study_uid, patient_id, study_date)

    # 1. Discover series in this study + pick FLAIR-3D and SWI-mag
    series_list = query_series_full(study_uid)
    picks = select_aria_series(series_list)
    log.info("picks: flair_3d=%s swi_mag=%s",
             picks["flair_3d"]["description"] if picks["flair_3d"] else None,
             picks["swi_mag"]["description"] if picks["swi_mag"] else None)
    if not any(picks.values()):
        return {"accession": acc, "study_uid": study_uid,
                "status": "skipped",
                "reason": "no_3d_flair_or_swi_mag_in_study",
                "n_series_seen": len(series_list)}

    # 2. Per modality: load baseline OR record as baseline
    bm = load_baselines()
    patient_bm = bm.get(patient_id, {})

    per_modality_report: Dict[str, Dict] = {}
    recorded_modalities: List[str] = []
    brain_mask: Optional[sitk.Image] = None
    brain_mask_loaded_for_baseline_path: Optional[str] = None
    # FLAIR registration drives SWI when both are present (same scanner
    # session shares LPS frame; FLAIR has rich brain signal that MI
    # converges on reliably, SWI doesn't). master_transform is the
    # current→baseline rigid transform from FLAIR.
    master_transform: Optional[sitk.Transform] = None

    for modality_key in ("flair_3d", "swi_mag"):
        pick = picks[modality_key]
        if pick is None:
            per_modality_report[modality_key] = {"status": "not_acquired"}
            continue

        # Always fetch the CURRENT image (we'll need it whether to record
        # baseline or to subtract).
        cur = fetch_modality(study_uid, acc, pick, modality_key)
        if cur is None:
            per_modality_report[modality_key] = {
                "status": "fetch_failed",
                "series_uid": pick["series_uid"],
                "description": pick["description"],
            }
            continue
        cur_img, cur_nifti = cur

        # No baseline recorded yet for this modality? Lock this study in
        # as the baseline and continue.
        if modality_key not in patient_bm:
            record_baseline(patient_id, modality_key,
                             study_uid=study_uid, study_date=study_date,
                             accession=acc, series_uid=pick["series_uid"],
                             nifti_path=cur_nifti)
            recorded_modalities.append(modality_key)
            per_modality_report[modality_key] = {
                "status": "recorded_as_baseline",
                "series_uid": pick["series_uid"],
                "description": pick["description"],
                "study_date": study_date,
                "nifti_path": str(cur_nifti),
            }
            patient_bm = load_baselines().get(patient_id, {})  # refresh
            continue

        # Subtract path
        baseline = patient_bm[modality_key]
        baseline_nifti = Path(baseline["nifti_path"])
        if not baseline_nifti.exists():
            log.warning("baseline NIfTI missing on disk: %s", baseline_nifti)
            per_modality_report[modality_key] = {
                "status": "baseline_nifti_missing",
                "baseline_study_uid": baseline["study_uid"],
            }
            continue
        baseline_img = sitk.ReadImage(str(baseline_nifti))

        # Brain mask: derive from baseline FLAIR once; reuse for both
        # modalities since both end up in baseline_FLAIR space if FLAIR
        # is the master baseline. (If FLAIR baseline absent but SWI
        # baseline exists, mask is derived from baseline SWI FLAIR
        # ... wait — they are different baselines. We use baseline of
        # the same modality, so the brain mask must be derived from the
        # baseline of THAT modality.)
        if str(baseline_nifti) != brain_mask_loaded_for_baseline_path:
            brain_mask = brain_mask_from_baseline_flair(baseline_nifti, acc)
            brain_mask_loaded_for_baseline_path = str(baseline_nifti)

        # Register into the CURRENT'S grid (preserves current FOV so
        # the cerebellum / vertex don't get cropped when baseline's
        # coverage differs, and slice numbering tracks the source PACS
        # study). Each modality registers independently with the
        # GEOMETRY initializer which is robust on SWI's sparse signal.
        # FLAIR-transfer-to-SWI was tried but each acquisition has its
        # own scanner prescription so the cross-modality reuse leaves a
        # residual misalignment that's visible as ghosting in the
        # subtraction.
        modality_label = "flair" if modality_key == "flair_3d" else "swi"
        reg: RegistrationResult = register_to_current_grid(
            cur_img, baseline_img, modality=modality_label,
        )

        # Subtract in current grid: current - baseline_resampled_into_current.
        # Sign convention (after invert_sign for SWI): positive Δ on
        # BOTH modalities = new pathology. On FLAIR positive Δ = new
        # hyperintense ARIA-E. On SWI we INVERT so positive Δ = new
        # dark microbleed (current is darker than baseline). The viewer
        # then uses one colormap convention for both.
        sub_base = reg.baseline_for_subtract or reg.resampled
        sub = subtract(reg.current_iso, sub_base, brain_mask=brain_mask,
                       invert_sign=(modality_key == "swi_mag"))

        vis_dir = VIS_DIR / acc
        vis_dir.mkdir(parents=True, exist_ok=True)
        sub_nifti = vis_dir / f"derived_{modality_label}.nii.gz"
        write_nifti(sub, sub_nifti)
        # Background = the current at 1mm iso (full FOV preserved).
        bg_nifti = vis_dir / f"current_{modality_label}.nii.gz"
        write_nifti(reg.current_iso, bg_nifti)
        png_paths = emit_subtraction_pngs(
            sub, modality_label,
            baseline_date=baseline["study_date"],
            current_date=study_date,
            out_dir=vis_dir,
            current=reg.current_iso,
        )
        emit_registration_quality_png(
            reg.current_iso, sub_base,
            vis_dir / f"registration_quality_{modality_label}.png",
            modality_label,
        )

        # Quantify abnormality from the subtraction (thresholds tuned on
        # a development cohort; see compute_abnormality_metrics for the
        # per-modality cutoffs). Surfaces a per-modality `abnormal`
        # boolean plus the raw numbers so radiologists can audit / tune.
        try:
            metrics = compute_abnormality_metrics(
                sub, reg.current_iso, modality_label,
                baseline=sub_base,
            )
        except Exception as exc:
            log.warning("abnormality metric failed for %s: %s",
                        modality_label, exc)
            metrics = {"abnormal": False, "error": str(exc)}

        per_modality_report[modality_key] = {
            "status":              "subtraction_complete",
            "current_series_uid":  pick["series_uid"],
            "current_description": pick["description"],
            "baseline_study_uid":  baseline["study_uid"],
            "baseline_accession":  baseline["accession"],
            "baseline_study_date": baseline["study_date"],
            "abnormality":         metrics,
            "registration": {
                "method":   reg.method,
                "accepted": reg.accepted,
                "elapsed_sec": round(reg.elapsed_sec, 1),
                **reg.metrics,
            },
            "subtraction_nifti": str(sub_nifti.relative_to(VIS_DIR)),
            "png_montage":       png_paths["montage"],
            "png_projection":    png_paths["projection"],
            "registration_quality_png": f"registration_quality_{modality_label}.png",
        }

    report = {
        "accession":         acc,
        "study_uid":         study_uid,
        "patient_id":        patient_id,
        "study_date":        study_date,
        "is_baseline":       bool(recorded_modalities)
                              and not any(
                                  v.get("status") == "subtraction_complete"
                                  for v in per_modality_report.values()),
        "baseline_modalities_recorded": recorded_modalities,
        "per_modality":      per_modality_report,
        "generated_at":      datetime.now().isoformat(),
    }
    return report
