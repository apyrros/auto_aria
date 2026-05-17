"""
auto_aria — voxelwise subtraction + visualization emitters.

subtract(current_registered, baseline, brain_mask=None) -> sitk.Image
    Returns ``current - baseline`` as a float32 image. Optionally zeros
    voxels outside ``brain_mask`` to suppress skull / scalp artifact.

PNG renderers produce three visualizations per modality:
    - 3-slice axial montage of the subtraction (windowed)
    - MIP (max intensity projection) for FLAIR; minIP for SWI
      (microbleeds are DARK on SWI → minIP highlights them)
    - registration-quality overlay (registered current edges over baseline)

NIfTI writer: standard nibabel-compatible .nii.gz.

Sign convention (matches the user-locked plan):
    current - baseline  for BOTH FLAIR and SWI-magnitude.
    On FLAIR sub: bright = new ARIA-E.
    On SWI-mag sub: dark = new ARIA-H (microbleed).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nibabel as nib
import SimpleITK as sitk

log = logging.getLogger("auto_aria.subtraction")


def _intensity_match(reference: sitk.Image, target: sitk.Image,
                      ) -> sitk.Image:
    """Histogram-match ``target`` to ``reference`` so their intensity
    distributions overlap. A simple linear (p1/p99) scale isn't enough
    when two scanners output different RF gain / receive normalization:
    the *shape* of the histogram differs, not just its scale. Without a
    full-distribution match the subtraction is dominated by a uniform
    parenchymal bias that drowns out focal microbleeds and ARIA-E."""
    ref32 = sitk.Cast(reference, sitk.sitkFloat32)
    tgt32 = sitk.Cast(target,    sitk.sitkFloat32)
    try:
        matcher = sitk.HistogramMatchingImageFilter()
        matcher.SetNumberOfHistogramLevels(1024)
        matcher.SetNumberOfMatchPoints(7)
        matcher.ThresholdAtMeanIntensityOn()
        matched = matcher.Execute(tgt32, ref32)
        log.info("histogram-matched target to reference (1024 levels, 7 pts)")
        return matched
    except Exception as exc:
        log.warning("histogram match failed (%s); falling back to p1/p99", exc)
        ref_arr = sitk.GetArrayFromImage(ref32)
        tgt_arr = sitk.GetArrayFromImage(tgt32)
        ref_fg = ref_arr[ref_arr > 0]; tgt_fg = tgt_arr[tgt_arr > 0]
        if ref_fg.size < 1000 or tgt_fg.size < 1000:
            return target
        rp1, rp99 = np.percentile(ref_fg, [1, 99])
        tp1, tp99 = np.percentile(tgt_fg, [1, 99])
        if tp99 - tp1 < 1e-6:
            return target
        scale = (rp99 - rp1) / (tp99 - tp1)
        offset = rp1 - scale * tp1
        scaled = (tgt_arr * scale + offset).astype(np.float32)
        out = sitk.GetImageFromArray(scaled)
        out.CopyInformation(target)
        return out


def subtract(current_registered: sitk.Image,
              baseline: sitk.Image,
              brain_mask: Optional[sitk.Image] = None,
              match_intensity: bool = True,
              highpass_sigma_mm: float = 15.0,
              invert_sign: bool = False,
              ) -> sitk.Image:
    """Return a focal-change image (current − baseline, high-pass filtered)
    as a float32 SimpleITK image, optionally brain-masked.

    Pipeline:
      1. (Optional) histogram-match baseline → current to flatten the
         scanner-side intensity-scale offset.
      2. Voxelwise current − baseline.
      3. (Optional) Subtract a heavily-blurred copy of the diff
         (``highpass_sigma_mm`` Gaussian) to remove smooth B0/B1
         inhomogeneity patterns that differ between vendors / sessions.
         Microbleeds and ARIA-E foci are 2–20 mm — much smaller than
         the bias patterns — so they survive the high-pass while
         the global drift is suppressed. Set sigma=0 to disable.
      4. (Optional) Negate the result so positive Δ = new pathology
         regardless of modality. SWI sets ``invert_sign=True`` so new
         microbleeds (currently darker than baseline → negative Δ)
         become positive, matching FLAIR's "bright = new ARIA-E"
         convention. This means BOTH modalities share one viewer
         colormap convention and one set of cal_min / cal_max.
    """
    cur = sitk.Cast(current_registered, sitk.sitkFloat32)
    base = sitk.Cast(baseline, sitk.sitkFloat32)
    if match_intensity:
        base = _intensity_match(cur, base)
    sub = sitk.Subtract(cur, base)
    if invert_sign:
        sub = sitk.Multiply(sub, -1.0)
        log.info("inverted subtraction sign — positive Δ now means "
                 "current is DARKER than baseline (new microbleed / "
                 "susceptibility)")

    if highpass_sigma_mm and highpass_sigma_mm > 0:
        try:
            blurred = sitk.SmoothingRecursiveGaussian(
                sub, sigma=highpass_sigma_mm,
            )
            sub = sitk.Subtract(sub, blurred)
            log.info("applied high-pass (σ=%.1fmm) to suppress smooth "
                     "scanner bias", highpass_sigma_mm)
        except Exception as exc:
            log.warning("high-pass filter failed: %s", exc)

    if brain_mask is not None:
        mask = sitk.Cast(brain_mask, sitk.sitkFloat32)
        if mask.GetSize() != sub.GetSize():
            log.warning("Brain mask shape %s != subtraction %s; skipping mask",
                        mask.GetSize(), sub.GetSize())
        else:
            n_mask_vox = int(sitk.GetArrayFromImage(mask).sum())
            if n_mask_vox == 0:
                # An empty mask would zero out the entire subtraction —
                # almost certainly a brain-extraction failure (e.g. CT
                # task run on an MR), not a real anatomic constraint.
                # Skip rather than destroy data.
                log.warning("Brain mask is empty (0 voxels) — skipping mask")
            else:
                sub = sitk.Multiply(sub, mask)
                log.info("Applied brain mask (%d non-zero voxels)", n_mask_vox)
    return sub


def compute_abnormality_metrics(subtraction: sitk.Image,
                                  current: sitk.Image,
                                  modality: str,
                                  baseline: Optional[sitk.Image] = None,
                                  ) -> dict:
    """Quantify how much "new pathology" signal is in the subtraction
    over the SHARED FOV of current + baseline.

    The denominator (and the focal-cluster search) is now restricted to
    voxels where BOTH studies imaged tissue — without this, slices the
    baseline didn't cover would otherwise appear as a giant slab of
    "all current intensity" Δ and dominate the percentage. The
    intersection mask also makes the metric fair when one study had a
    larger axial coverage than the other.

    Both modalities are scored on the SAME convention (positive Δ =
    new pathology, because the SWI sub is sign-inverted upstream).
    """
    sub_arr = sitk.GetArrayFromImage(subtraction).astype(np.float32)
    cur_arr = sitk.GetArrayFromImage(current).astype(np.float32)

    cur_nonzero = cur_arr[cur_arr > 0]
    if cur_nonzero.size < 1000:
        return {"abnormal": False, "reason": "current_too_small"}
    fg_thresh_cur = float(np.percentile(cur_nonzero, 5))
    cur_mask = cur_arr > fg_thresh_cur

    if baseline is not None:
        base_arr = sitk.GetArrayFromImage(baseline).astype(np.float32)
        base_nonzero = base_arr[base_arr > 0]
        if base_nonzero.size < 1000:
            overlap_mask = cur_mask                # fall back to cur-only
            coverage_pct = float("nan")
        else:
            fg_thresh_base = float(np.percentile(base_nonzero, 5))
            base_mask = base_arr > fg_thresh_base
            overlap_mask = cur_mask & base_mask
            coverage_pct = round(100.0 * overlap_mask.sum()
                                 / max(cur_mask.sum(), 1), 1)
    else:
        overlap_mask = cur_mask
        coverage_pct = float("nan")

    n_overlap = int(overlap_mask.sum())
    if n_overlap < 1000:
        return {"abnormal": False, "reason": "overlap_too_small",
                "coverage_pct": coverage_pct}

    if modality.lower().startswith("flair"):
        delta_thresh    = 200.0
        pct_cutoff_pct  = 1.0
        focal_thresh    = 200.0
        n_focal_cutoff  = 25
    else:                          # swi
        delta_thresh    = 500.0
        pct_cutoff_pct  = 5.0
        focal_thresh    = 500.0
        n_focal_cutoff  = 50

    delta_in_overlap = sub_arr[overlap_mask]
    n_pos = int(np.sum(delta_in_overlap > delta_thresh))
    pct_pos = 100.0 * n_pos / max(n_overlap, 1)

    # Connected-component sizing — restrict to overlap so we don't count
    # spurious "clusters" sitting on edge slabs that baseline didn't see.
    try:
        from scipy import ndimage as ndi
        focal_mask = (sub_arr > focal_thresh) & overlap_mask
        lbl, n_cc = ndi.label(focal_mask)
        sizes = np.bincount(lbl.flat)[1:] if n_cc > 0 else np.array([])
        n_focal = int(((sizes >= 3) & (sizes <= 50)).sum())
        n_large = int((sizes > 200).sum())
    except Exception:
        n_cc = n_focal = n_large = 0

    abnormal = pct_pos >= pct_cutoff_pct or n_focal >= n_focal_cutoff

    return {
        "delta_threshold":   delta_thresh,
        "pct_overlap_above": round(pct_pos, 2),
        "pct_cutoff":        pct_cutoff_pct,
        "n_clusters_total":  int(n_cc),
        "n_focal_clusters":  n_focal,
        "n_focal_cutoff":    n_focal_cutoff,
        "n_large_clusters":  n_large,
        "n_overlap_voxels":  n_overlap,
        "n_current_voxels":  int(cur_mask.sum()),
        "coverage_pct":      coverage_pct,
        "abnormal":          bool(abnormal),
    }


def write_nifti(image: sitk.Image, path: Path) -> None:
    """Save SimpleITK image to NIfTI .nii.gz at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))
    log.info("wrote NIfTI: %s", path)


def _axial_montage(arr: np.ndarray, slices: Tuple[int, int, int],
                   window: Tuple[float, float], title: str,
                   out_path: Path) -> None:
    """3-slice axial montage."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    vmin = window[0] - window[1] / 2
    vmax = window[0] + window[1] / 2
    for ax, z in zip(axes, slices):
        z = max(0, min(arr.shape[0] - 1, z))
        ax.imshow(arr[z, :, :], cmap="gray", vmin=vmin, vmax=vmax,
                  origin="upper", interpolation="lanczos")
        ax.set_title(f"z={z}")
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _anatomy_overlay_panel(current_arr: np.ndarray,
                             sub_arr: np.ndarray,
                             modality: str,
                             title: str,
                             out_path: Path) -> None:
    """Replacement for the MIP dashboard overview.

    Renders 3 axial slices (low / mid / high in the brain) with the
    CURRENT anatomy in gray and the abnormal-Δ regions highlighted in
    color. Far more useful at-a-glance than a raw MIP collapse — the
    radiologist sees which lobe / region of the actual anatomy the
    change sits in, and only voxels above the abnormality threshold
    paint, so background noise stays neutral.

    Color: warm (yellow→red) for positive Δ (= new pathology after
    upstream SWI sign-flip), cool (cyan→blue) for negative Δ
    (= regressed/decreased findings). Both colormaps are dimmed below
    a per-modality floor.
    """
    n_z = current_arr.shape[0]
    # Pick slices that span the brain volume; clip to valid range.
    fracs = (0.30, 0.50, 0.70)
    z_idx = [max(0, min(n_z - 1, int(round(n_z * f)))) for f in fracs]

    # Anatomy windowing — use percentile so we don't get blown out by
    # bright skull / scalp pixels.
    cur_fg = current_arr[current_arr > 0]
    if cur_fg.size > 100:
        anat_vmin = float(np.percentile(cur_fg, 1))
        anat_vmax = float(np.percentile(cur_fg, 99))
    else:
        anat_vmin, anat_vmax = float(current_arr.min()), float(current_arr.max())

    if modality.lower().startswith("flair"):
        pos_floor, pos_top = 50, 300       # bright Δ on FLAIR = new ARIA-E
        neg_floor, neg_top = -50, -300
    else:                                    # swi (sign-flipped upstream)
        pos_floor, pos_top = 30, 200       # bright Δ on SWI = new microbleed
        neg_floor, neg_top = -30, -200

    fig, axes = plt.subplots(1, 3, figsize=(14, 5),
                              gridspec_kw=dict(wspace=0.02))
    for ax, z in zip(axes, z_idx):
        anat = current_arr[z, :, :]
        sub  = sub_arr[z, :, :]
        ax.imshow(anat, cmap="gray", vmin=anat_vmin, vmax=anat_vmax,
                  origin="upper", interpolation="lanczos")
        # Positive Δ → warm overlay
        pos_mask = np.where(sub > pos_floor, sub, np.nan)
        ax.imshow(pos_mask, cmap="autumn", alpha=0.75,
                  vmin=pos_floor, vmax=pos_top,
                  origin="upper", interpolation="lanczos")
        # Negative Δ → cool overlay
        neg_mask = np.where(sub < neg_floor, sub, np.nan)
        ax.imshow(neg_mask, cmap="cool", alpha=0.55,
                  vmin=neg_top, vmax=neg_floor,
                  origin="upper", interpolation="lanczos")
        ax.set_title(f"z={z}", fontsize=10, color="#cbd5e1")
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.patch.set_facecolor("#0a0a14")
    fig.suptitle(title, color="#e2e8f0", fontsize=11)
    fig.savefig(out_path, dpi=120, bbox_inches="tight",
                facecolor="#0a0a14")
    plt.close(fig)


def emit_subtraction_pngs(subtraction: sitk.Image,
                           modality: str,
                           baseline_date: str,
                           current_date: str,
                           out_dir: Path,
                           current: Optional[sitk.Image] = None,
                           ) -> dict:
    """Write two PNGs per modality: the raw 3-slice subtraction montage
    plus an anatomy+overlay overview. The overview replaces the older
    MIP collapse because the MIP washed out anatomy and made it hard to
    localize findings."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arr = sitk.GetArrayFromImage(subtraction).astype(np.float32)
    n_z = arr.shape[0]
    slices = (int(n_z * 0.35), int(n_z * 0.5), int(n_z * 0.65))

    if modality.lower().startswith("flair"):
        window = (0.0, 600.0)
        label = "bright = new ARIA-E"
    else:
        # SWI sub is INVERTED upstream — positive Δ now means new
        # microbleed. Same convention as FLAIR.
        window = (0.0, 400.0)
        label = "bright = new ARIA-H microbleed"

    montage_path = out_dir / f"sub_{modality}_slices.png"
    overview_path = out_dir / f"sub_{modality}_mip.png"   # keep filename
    _axial_montage(arr, slices, window,
                    f"ARIA SUB {modality.upper()} "
                    f"(current {current_date} − baseline {baseline_date})",
                    montage_path)

    if current is not None:
        cur_arr = sitk.GetArrayFromImage(current).astype(np.float32)
        _anatomy_overlay_panel(
            cur_arr, arr, modality,
            f"ARIA {modality.upper()} — Δ on anatomy ({label})",
            overview_path,
        )
    else:
        # Fallback for callers that haven't passed the anatomy image —
        # still render a 3-slice raw subtraction so the dashboard slot
        # isn't empty.
        _axial_montage(arr, slices, window,
                        f"ARIA SUB {modality.upper()} — Δ only",
                        overview_path)
    return {"montage": montage_path.name, "projection": overview_path.name}


def emit_registration_quality_png(registered: sitk.Image,
                                    baseline: sitk.Image,
                                    out_path: Path,
                                    modality: str) -> None:
    """Overlay registered-current edges on baseline gray, mid-axial slice
    only. Visual sanity check that the rigid transform converged."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reg_arr  = sitk.GetArrayFromImage(registered).astype(np.float32)
    base_arr = sitk.GetArrayFromImage(baseline).astype(np.float32)
    z = reg_arr.shape[0] // 2

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    vmax = float(np.percentile(base_arr, 99))
    for ax, img, title in [
        (axes[0], base_arr[z], f"baseline {modality} z={z}"),
        (axes[1], reg_arr[z],  f"registered current {modality} z={z}"),
    ]:
        ax.imshow(img, cmap="gray", vmin=0, vmax=vmax,
                  origin="upper", interpolation="lanczos")
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])

    # Difference panel
    diff = reg_arr[z] - base_arr[z]
    dmax = float(np.percentile(np.abs(diff), 99))
    axes[2].imshow(diff, cmap="bwr", vmin=-dmax, vmax=dmax,
                    origin="upper", interpolation="lanczos")
    axes[2].set_title("diff (registered − baseline)")
    axes[2].set_xticks([]); axes[2].set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    log.info("wrote registration-quality PNG: %s", out_path)
