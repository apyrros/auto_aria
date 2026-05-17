"""
auto_aria — strict DICOM series-selection filters.

Two functions:

  select_flair_3d(series_list)        -> dict or None
  select_swi_magnitude(series_list)   -> dict or None

Each consumes the per-series metadata list returned by
shared.orthanc_client.query_series_metadata(...) — same dict shape every
other worker uses — and returns the single best-matching series for
that modality, or None if none qualifies.

Rules are encoded as cheap predicates with explicit exclusion lists so
they're easy to audit and adjust. Vendor-specific patterns (GE SWAN,
Siemens SWI, Philips SWIp) are handled in the SWI filter.

Tie-breaker (when multiple candidates pass): most slices →
smallest slice thickness → newest SeriesNumber. Same rule for both
modalities.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

log = logging.getLogger("auto_aria.series_select")

# -----------------------------------------------------------------------------
# Common helpers
# -----------------------------------------------------------------------------

def _str(s) -> str:
    if s is None:
        return ""
    return str(s)


def _lower(s) -> str:
    return _str(s).lower()


def _image_type(s: Dict) -> List[str]:
    """ImageType may be a list, a backslash-joined string, or comma-joined.
    Normalize to a list of upper-case tokens."""
    it = s.get("image_type") or s.get("ImageType") or []
    if isinstance(it, str):
        for sep in ("\\", ",", "/", " "):
            if sep in it:
                it = it.replace(sep, "|")
        toks = [t.strip().upper() for t in it.split("|") if t.strip()]
    elif isinstance(it, list):
        toks = [str(t).strip().upper() for t in it if str(t).strip()]
    else:
        toks = []
    return toks


def _slice_count(s: Dict) -> int:
    for k in ("instance_count", "InstanceCount", "n_instances", "n_slices"):
        v = s.get(k)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    return 0


def _slice_thickness(s: Dict) -> Optional[float]:
    for k in ("slice_thickness_mm", "SliceThickness", "slice_thickness"):
        v = s.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    return None


def _series_number(s: Dict) -> int:
    for k in ("series_number", "SeriesNumber"):
        v = s.get(k)
        if v is not None:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    return 0


def _mr_acq_type(s: Dict) -> str:
    """Returns "3D", "2D", or "" — MRAcquisitionType (0018,0023)."""
    for k in ("mr_acquisition_type", "MRAcquisitionType", "acquisition_type"):
        v = s.get(k)
        if v:
            return _str(v).strip().upper()
    return ""


def _scanning_seq(s: Dict) -> str:
    for k in ("scanning_sequence", "ScanningSequence"):
        v = s.get(k)
        if v:
            return _str(v).upper()
    return ""


def _sequence_variant(s: Dict) -> str:
    for k in ("sequence_variant", "SequenceVariant"):
        v = s.get(k)
        if v:
            return _str(v).upper()
    return ""


def _pulse_seq(s: Dict) -> str:
    for k in ("sequence_name", "SequenceName", "pulse_sequence_name",
              "PulseSequenceName"):
        v = s.get(k)
        if v:
            return _str(v).upper()
    return ""


def _is_modality_mr(s: Dict) -> bool:
    return _str(s.get("modality") or s.get("Modality")).upper() == "MR"


# -----------------------------------------------------------------------------
# 3D FLAIR
# -----------------------------------------------------------------------------

# FLAIR identity in SeriesDescription (case-insensitive). Negative
# lookaheads exclude 2D and post-contrast.
_FLAIR_DESC_RE = re.compile(
    r"(?i)"
    r"(?=.*flair)"
    r"(?!.*\b2d\b)(?!.*\b2-?d\b)"
    r"(?!.*\bpost\b)(?!.*\b\+c\b)(?!.*\bgad\b)(?!.*contrast)"
)

_FLAIR_3D_HINTS = ("3D", "CUBE", "SPACE", "BRAVO", "VISTA", "ISO")

_FLAIR_EXCLUDE_DESC_RE = re.compile(
    r"(?i)\b(mip|min_?ip|derived|proc|filt|secondary|screenshot|scout)\b"
)


def _is_flair_3d(s: Dict) -> bool:
    if not _is_modality_mr(s):
        return False
    desc = _str(s.get("description") or s.get("SeriesDescription"))
    if _FLAIR_EXCLUDE_DESC_RE.search(desc):
        return False
    image_type = _image_type(s)
    if "DERIVED" in image_type or "SECONDARY" in image_type:
        return False
    # FLAIR identity check — any of:
    #   (a) MRAcquisitionType is 3D AND description matches FLAIR pattern
    #   (b) Pulse sequence name contains FLAIR
    #   (c) ScanningSequence has IR + SequenceVariant has SK
    is_flair = (
        _FLAIR_DESC_RE.search(desc) is not None
        or "FLAIR" in _pulse_seq(s)
        or ("IR" in _scanning_seq(s) and "SK" in _sequence_variant(s))
    )
    if not is_flair:
        return False

    # 3D check — strongest signal is MRAcquisitionType=3D. Fallback heuristics:
    # description contains 3D hint, or slice count is high (>= 100) AND
    # slice thickness is thin (<= 2 mm).
    acq = _mr_acq_type(s)
    if acq == "3D":
        return True
    if acq == "2D":
        return False  # explicit 2D, reject
    desc_upper = desc.upper()
    if any(h in desc_upper for h in _FLAIR_3D_HINTS):
        return True
    n = _slice_count(s)
    th = _slice_thickness(s) or 999.0
    if n >= 100 and th <= 2.0:
        return True
    return False


_AXIAL_DESC_RE = re.compile(r"(?i)\b(ax|axial|tra|transverse)\b")
_NON_AXIAL_DESC_RE = re.compile(
    r"(?i)(?:^|[\s_])(v?[\s_]*cor|coronal|v?[\s_]*sag|sagittal)\b"
)


def _orientation_rank(s: Dict) -> int:
    """0 = axial / unknown (preferred), 1 = reformat (deprefed).

    Isotropic 3D acquisitions are commonly stored as three reformats
    (AX/COR/SAG) with identical slice counts. For registration the axial
    stack is the de facto standard; explicit COR/SAG reformats are worse
    because they re-sample the source volume and add interpolation noise.
    """
    desc = _str(s.get("description") or s.get("SeriesDescription"))
    if _NON_AXIAL_DESC_RE.search(desc) and not _AXIAL_DESC_RE.search(desc):
        return 1
    return 0


def _tie_breaker_sort_key(s: Dict):
    # Axial first, then highest slice count, then smallest thickness,
    # then highest SeriesNumber.
    return (
        _orientation_rank(s),
        -_slice_count(s),
        _slice_thickness(s) if _slice_thickness(s) is not None else 999.0,
        -_series_number(s),
    )


def select_flair_3d(series_list: List[Dict]) -> Optional[Dict]:
    """Pick the single best 3D FLAIR. Returns the source dict (with extra
    `_aria_kind: "flair_3d"` annotated), or None."""
    cands = [s for s in series_list if _is_flair_3d(s)]
    if not cands:
        log.info("select_flair_3d: no candidates among %d series",
                 len(series_list))
        return None
    cands.sort(key=_tie_breaker_sort_key)
    picked = dict(cands[0])
    picked["_aria_kind"] = "flair_3d"
    rejected = [c.get("description", "?") for c in cands[1:]]
    log.info("select_flair_3d: picked '%s' (n=%d, th=%s) over %d alternates: %s",
             picked.get("description"), _slice_count(picked),
             _slice_thickness(picked), len(rejected), rejected[:3])
    return picked


# -----------------------------------------------------------------------------
# SWI magnitude
# -----------------------------------------------------------------------------

# Inclusion: SWI / SWAN / Philips "sSWIp" in the description.
# (\b doesn't anchor against the lowercase 's' prefix in 'sSWIp', so we
# match the SWI/SWIp token without a word-boundary requirement to the
# left.)
_SWI_INCLUDE_DESC_RE = re.compile(r"(?i)(?:\bswan\b|swip?\b)")

# Hard exclusions (any match -> reject). Note: a bare "SWIp" prefix is
# NOT exclusion-worthy — Philips uses "sSWIp m" / "sSWIp p" where the
# trailing m/p is the magnitude/phase split. The phase rule below picks
# up the phase case directly.
_SWI_PHILIPS_PHASE_RE = re.compile(r"(?i)swip?\s+p\b")   # "sSWIp p"
_SWI_PHILIPS_MAG_RE   = re.compile(r"(?i)swip?\s+m\b")   # "sSWIp m"
# Letter-only boundaries — `\b` treats `_` as a word char, which lets
# vendor-processed names like `FILT_PHA:` and `_PHA:` slip past a plain
# `\bpha\b` / `\bfilt\b`. (?<![A-Za-z]) / (?![A-Za-z]) correctly treats
# underscore as a separator.
_LB, _RB = r"(?<![A-Za-z])", r"(?![A-Za-z])"
_SWI_EXCLUDE_DESC_RE = re.compile(
    rf"(?i){_LB}("
    r"phase|pha|"                    # phase image (incl. PHA prefix/suffix)
    r"minip|min_?ip|mip|mpr|"        # projection / reformat
    r"filt|proc|derived|secondary|"  # processed / derived
    r"screenshot|scout"
    rf"){_RB}"
)

# Image-type tokens that mark this as something we DON'T want.
_SWI_EXCLUDE_IMAGE_TYPE = {"PHASE", "MIN_IP", "MINIP", "MNIP",
                            "MAGN_AND_PHASE", "DERIVED", "SECONDARY"}

# Image-type tokens that mark MAGNITUDE explicitly.
_SWI_MAGNITUDE_HINTS = {"MAGNITUDE", "M", "MAG", "MAGN"}


def _is_swi_magnitude(s: Dict) -> bool:
    if not _is_modality_mr(s):
        return False
    desc = _str(s.get("description") or s.get("SeriesDescription"))
    if not _SWI_INCLUDE_DESC_RE.search(desc):
        return False
    # Philips: "sSWIp p" = phase (reject); "sSWIp m" = magnitude (accept,
    # short-circuit the broader exclusion list which would otherwise
    # reject on the bare "swip" prefix that's part of every Philips
    # SWI series description).
    if _SWI_PHILIPS_PHASE_RE.search(desc):
        return False
    if _SWI_PHILIPS_MAG_RE.search(desc):
        # Skip the rest of the exclusion list — this is the magnitude.
        pass
    elif _SWI_EXCLUDE_DESC_RE.search(desc):
        return False

    image_type = set(_image_type(s))
    if image_type & _SWI_EXCLUDE_IMAGE_TYPE:
        return False

    # Magnitude evidence — any of:
    #   (a) Image-type token in magnitude set
    #   (b) Description explicitly says "MAG"
    #   (c) GE SWAN, Siemens "AX SWI", Philips raw SWI default to magnitude
    #       when no PHASE/derived marker is present
    has_explicit_magnitude = (
        bool(image_type & _SWI_MAGNITUDE_HINTS)
        or "MAG" in desc.upper()
    )
    # SWI/SWAN default: vendor's source image without a PHASE/derived
    # marker is the magnitude scan. Our PACS rarely sends ImageType on a
    # C-FIND series-level response so this fallback is what fires in
    # production. Exclusion regex above already rejects swip/phase/minip.
    is_default_magnitude = (
        bool(_SWI_INCLUDE_DESC_RE.search(desc))
        and not (image_type & {"PHASE", "PHA"})
    )

    if not (has_explicit_magnitude or is_default_magnitude):
        return False

    # Acquisition-type / slice-count gate: SWI is fine at 2D-AX (most
    # vendors) or 3D-multislab. Reject only when MRAcquisitionType is
    # explicitly 2D AND slice count is suspiciously low (e.g. a single
    # localizer or screenshot dump).
    acq = _mr_acq_type(s)
    n = _slice_count(s)
    if acq == "2D" and n and n < 20:
        return False
    return True


# SWI variant preference (lower is better — used as the FIRST key in the
# SWI tie-breaker so we lock onto the same image type across baseline +
# current studies).
#
#   0 — Philips raw magnitude  ("sSWIp m" / "SWIp m")
#   1 — generic raw magnitude  (vendor explicitly tags MAGNITUDE in
#                               ImageType, or a SWAN series with no
#                               processing markers)
#   2 — generic SWI series with no clear marker  ("AX SWI")
#   3 — anything else that snuck past the filter
#
# Picking the same TIER on both studies is the single biggest reliability
# fix for cross-study subtraction. Different image types ("AX SWI" =
# vendor-processed display, "sSWIp m" = raw magnitude) have totally
# different intensity ranges and the subtraction is meaningless.
_SWI_PHILIPS_MAG_TIER  = re.compile(r"(?i)swip?\s+m\b")

def _swi_variant_rank(s: Dict) -> int:
    desc = _str(s.get("description") or s.get("SeriesDescription"))
    if _SWI_PHILIPS_MAG_TIER.search(desc):
        return 0
    image_type = set(_image_type(s))
    if (image_type & _SWI_MAGNITUDE_HINTS) or "MAG" in desc.upper():
        return 1
    if re.search(r"(?i)\bswan\b", desc):
        return 1
    return 2


def _swi_sort_key(s: Dict):
    # First key: SWI variant rank (lock onto the same image type).
    # Then axial > reformat, more slices, thinner, then SeriesNumber.
    return (
        _swi_variant_rank(s),
        _orientation_rank(s),
        -_slice_count(s),
        _slice_thickness(s) if _slice_thickness(s) is not None else 999.0,
        -_series_number(s),
    )


def select_swi_magnitude(series_list: List[Dict]) -> Optional[Dict]:
    """Pick the single best SWI/SWAN magnitude series. Returns source
    dict with `_aria_kind: "swi_mag"`, or None."""
    cands = [s for s in series_list if _is_swi_magnitude(s)]
    if not cands:
        log.info("select_swi_magnitude: no candidates among %d series",
                 len(series_list))
        return None
    cands.sort(key=_swi_sort_key)
    picked = dict(cands[0])
    picked["_aria_kind"] = "swi_mag"
    rejected = [(c.get("description", "?"), _swi_variant_rank(c))
                for c in cands[1:]]
    log.info("select_swi_magnitude: picked '%s' (variant_rank=%d, n=%s) "
             "over %d alternates: %s",
             picked.get("description"), _swi_variant_rank(picked),
             _slice_count(picked), len(rejected), rejected[:3])
    return picked


# -----------------------------------------------------------------------------
# Combined driver
# -----------------------------------------------------------------------------

def select_aria_series(series_list: List[Dict]) -> Dict[str, Optional[Dict]]:
    """Return {'flair_3d': <series_dict|None>, 'swi_mag': <series_dict|None>}.

    Both can be present, one can be missing (handled downstream as
    partial-pair processing), or both can be missing (study skipped).
    """
    return {
        "flair_3d": select_flair_3d(series_list),
        "swi_mag":  select_swi_magnitude(series_list),
    }
