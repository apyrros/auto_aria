"""
auto_aria — configuration.

Detects newly-arrived MR Brain studies whose StudyDescription contains
the word "ARIA" (Amyloid-Related Imaging Abnormalities monitoring on
anti-amyloid antibody therapy), finds prior ARIA studies for the same
patient, coregisters the 3D FLAIR and SWI-magnitude series against the
patient's BASELINE ARIA, and publishes the voxelwise subtraction so the
radiologist can see new ARIA-E (FLAIR-bright) and ARIA-H (SWI-dark)
foci that appeared since baseline.

Per-modality baseline tracking: a patient's FLAIR-baseline and
SWI-baseline can come from different ARIA studies if the first study
happened to be missing one of the two acquisitions. Once a 3D series
of that modality lands, that study locks in as baseline for that
modality. Future ARIA studies always subtract against the locked
baseline (not against the immediately-prior study).

Output goes to a self-contained dashboard at port 8521 — no DICOM
push back to PACS in v1.
"""
from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent

# Data layout
DICOM_DIR = APP_DIR / "data" / "dicom"
NIFTI_DIR = APP_DIR / "data" / "nifti"
JSON_DIR  = APP_DIR / "json"
VIS_DIR   = APP_DIR / "visualizations"
LOG_DIR   = APP_DIR / "logs"
BASELINES_FILE = APP_DIR / "baselines.json"

for d in (DICOM_DIR, NIFTI_DIR, JSON_DIR, VIS_DIR, LOG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# PACS detection
# -----------------------------------------------------------------------------
# Token to match in StudyDescription. Whole-word case-insensitive — avoids
# matches like "MARIANNA". Tuned per user spec.
ARIA_TOKEN_REGEX = os.getenv("ARIA_TOKEN_REGEX", r"\bARIA\b")

# Modality filter for PACS queries.
ARIA_MODALITY = "MR"

# How often the worker polls PACS for new studies.
POLL_INTERVAL = int(os.getenv("ARIA_POLL_INTERVAL", "120"))    # seconds

# How far back the worker looks for new studies on each poll. 1 day keeps
# the query cheap; older studies get caught on backfill or explicit
# --reprocess. For patient-prior lookups we use unbounded date range (the
# baseline can be from years ago).
QUERY_BACK_DAYS = int(os.getenv("ARIA_QUERY_BACK_DAYS", "1"))

# Wait this long after StudyDate before processing — avoids racing the
# tech mid-acquisition (PACS may show series count growing).
MIN_STUDY_AGE_MIN = int(os.getenv("ARIA_MIN_STUDY_AGE_MIN", "30"))

# -----------------------------------------------------------------------------
# Registration
# -----------------------------------------------------------------------------
# Number of SimpleITK multi-resolution pyramid levels for rigid 3D.
REGISTRATION_LEVELS = int(os.getenv("ARIA_REGISTRATION_LEVELS", "4"))

# Acceptance threshold for Mattes Mutual Information final value. MI is
# negative; lower is better. > this value = poor registration. If poor,
# fall back to ANTs if installed, else flag the report.
MI_QUALITY_THRESHOLD = float(os.getenv("ARIA_QUALITY_MI_MAX", "-0.20"))

# Skip ANTs fallback entirely (e.g. during smoke tests).
DISABLE_ANTS_FALLBACK = os.getenv("ARIA_DISABLE_ANTS", "0") == "1"

# -----------------------------------------------------------------------------
# Subtraction / publication
# -----------------------------------------------------------------------------
# If True, also build DICOM SOP instances and (later) C-STORE them back
# to PACS. v1 = False; the dashboard is the only output surface.
PUBLISH_DICOM = os.getenv("ARIA_PUBLISH_DICOM", "0") == "1"

# Visualization defaults (window center / width per modality, in HU-like
# units after we map intensities into a comparable range).
FLAIR_WINDOW = (100, 400)
SWI_WINDOW   = (0, 200)

# Mask non-brain voxels in the subtraction. Disabled by default: TS's
# `total` task is CT-only (returns 0-voxel brain on FLAIR) and there is
# no production-quality TS MR brain task. A proper MR brain extraction
# (HD-BET / SynthStrip) is a v2 ask; until then the radiologist reads
# the un-masked subtraction.
APPLY_BRAIN_MASK = os.getenv("ARIA_APPLY_BRAIN_MASK", "0") == "1"

# -----------------------------------------------------------------------------
# Cache rotation
# -----------------------------------------------------------------------------
# Drop cached NIfTIs older than this — except entries listed as current
# baselines in baselines.json (those are pinned).
NIFTI_RETENTION_DAYS = int(os.getenv("ARIA_NIFTI_RETENTION_DAYS", "90"))

# How often the cleanup pass runs.
CLEANUP_INTERVAL_HOURS = int(os.getenv("ARIA_CLEANUP_INTERVAL_HOURS", "24"))
