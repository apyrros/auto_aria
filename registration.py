"""
auto_aria — rigid 3D coregistration.

Primary path: SimpleITK Mattes MI + VersorRigid3DTransform + 4-level
multi-resolution pyramid. Fast (no GPU needed), well-validated for
same-patient FLAIR-to-FLAIR and SWI-to-SWI alignment.

Fallback: ANTs `Rigid` via antspyx — invoked only when SimpleITK's
final MI fails the quality threshold AND antspyx is installed. ANTs
is more robust to vendor / protocol mismatches at the cost of a much
heavier dependency.

Interpolation is per-modality:
    FLAIR        → linear  (smooth, edges preserved adequately)
    SWI mag      → cubic   (preserves 1-3 voxel microbleed contrast)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import SimpleITK as sitk

from config_aria import (
    DISABLE_ANTS_FALLBACK,
    MI_QUALITY_THRESHOLD,
    REGISTRATION_LEVELS,
)

log = logging.getLogger("auto_aria.registration")


@dataclass
class RegistrationResult:
    """Output of a rigid 3D coregistration run."""
    resampled: sitk.Image                       # current resampled into baseline space
    transform: sitk.Transform                   # the rigid transform
    metrics: Dict[str, Any] = field(default_factory=dict)
    accepted: bool = True
    method: str = "simpleitk"                   # "simpleitk" or "ants"
    elapsed_sec: float = 0.0
    baseline_for_subtract: Optional[sitk.Image] = None
    """The baseline image at the same grid as ``resampled``. Callers
    should subtract against this — not the original-resolution baseline —
    because :func:`register_rigid` may downsample for memory."""
    current_iso: Optional[sitk.Image] = None
    """Current-study volume at 1 mm iso in its own scanner frame. When
    populated (by ``register_to_current_grid`` or
    ``apply_to_current_grid``) this is the display background — preserves
    the current study's FOV so the cerebellum / vertex don't get cropped
    when the baseline has different coverage."""


def _interpolator_for(modality: str) -> int:
    # Linear is fine for rigid: registration shifts whole voxels by sub-mm
    # amounts and the human eye reads subtraction at the slice level. Cubic
    # B-spline doubles peak memory on multi-hundred-million-voxel SWI
    # volumes (Philips ARIA SWI ships at 0.23 mm in-plane), which has
    # caused SimpleITK to SIGKILL on this server. Microbleed contrast
    # remains intact at 1 mm isotropic output.
    return sitk.sitkLinear


# Pre-registration downsample target. Philips 7T-style SWI lands at
# 0.23 mm in-plane × 0.5 mm through-plane = ~400 M voxels per volume,
# which OOMs SimpleITK's 4-level pyramid + B-spline resample. 1 mm iso
# is the standard human-radiologist read resolution for ARIA
# monitoring (microbleeds are 2-5 mm; ARIA-E is much larger), and it
# brings even the worst-case SWI volume down to ~3 M voxels.
_TARGET_SPACING_MM = 1.0


def _resample_to_iso(img: sitk.Image,
                      target_spacing_mm: float = _TARGET_SPACING_MM,
                      interp: int = sitk.sitkLinear) -> sitk.Image:
    """Resample ``img`` to ``target_spacing_mm`` isotropic, preserving its
    origin and direction. New size = ceil(old_size * old_spacing /
    target_spacing). No-op if the image is already coarser than target.

    For large downsample ratios (typical of Philips ultra-high-res SWI
    at 0.15 mm in-plane → 1 mm iso = 6.5×) plain linear interpolation
    aliases — the resampled image looks pixelated / blocky. Two-step
    fix: Gaussian pre-smooth with σ tuned to the per-axis downsample
    factor (matches the standard anti-aliasing rule σ ≈ 0.5 × Δspacing),
    then standard linear resample on the band-limited image.
    """
    old_size    = img.GetSize()
    old_spacing = img.GetSpacing()
    if all(s >= target_spacing_mm * 0.99 for s in old_spacing):
        return img

    # Per-axis downsample factor; only pre-blur axes where we're actually
    # downsampling enough that aliasing matters (>1.5×).
    factors = [target_spacing_mm / s for s in old_spacing]
    sigmas  = [max(0.0, 0.5 * (target_spacing_mm - s))
               for s in old_spacing]
    if any(f > 1.5 for f in factors) and any(sg > 0 for sg in sigmas):
        try:
            img = sitk.SmoothingRecursiveGaussian(
                sitk.Cast(img, sitk.sitkFloat32), sigma=sigmas,
            )
        except Exception as exc:
            log.warning("anti-alias pre-smooth failed (%s); proceeding "
                        "without — output may look pixelated", exc)

    new_spacing = (target_spacing_mm,) * 3
    new_size = [int(round(o * s / target_spacing_mm))
                for o, s in zip(old_size, old_spacing)]
    return sitk.Resample(img,
                         new_size,
                         sitk.Transform(),
                         interp,
                         img.GetOrigin(),
                         new_spacing,
                         img.GetDirection(),
                         0.0,
                         img.GetPixelID())


def _sitk_rigid(current: sitk.Image, baseline: sitk.Image,
                init_mode: str = "geometry") -> RegistrationResult:
    """SimpleITK rigid 3D registration. Always returns a result; check
    `result.accepted` for quality.

    ``init_mode``: ``"geometry"`` (default — image-center based, robust
    on low-signal modalities like SWI) or ``"moments"`` (center of mass;
    can drift catastrophically when the modality has sparse hot voxels).
    """
    t0 = time.time()
    cur_f = sitk.Cast(current, sitk.sitkFloat32)
    base_f = sitk.Cast(baseline, sitk.sitkFloat32)

    init_filter = (sitk.CenteredTransformInitializerFilter.MOMENTS
                   if init_mode == "moments"
                   else sitk.CenteredTransformInitializerFilter.GEOMETRY)
    init = sitk.CenteredTransformInitializer(
        base_f, cur_f, sitk.VersorRigid3DTransform(), init_filter,
    )

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=64)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.25, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=200,
        gradientMagnitudeTolerance=1e-6,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    # Multi-resolution pyramid
    shrink_factors = [2 ** (REGISTRATION_LEVELS - 1 - i)
                      for i in range(REGISTRATION_LEVELS)]
    smoothing_sigmas = [max(0.0, REGISTRATION_LEVELS - 1 - i)
                        for i in range(REGISTRATION_LEVELS)]
    reg.SetShrinkFactorsPerLevel(shrinkFactors=shrink_factors)
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=smoothing_sigmas)
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init, inPlace=False)

    initial_mi = reg.MetricEvaluate(base_f, cur_f)
    try:
        final_transform = reg.Execute(base_f, cur_f)
    except RuntimeError as exc:
        log.warning("SimpleITK registration raised: %s", exc)
        return RegistrationResult(
            resampled=current, transform=sitk.Transform(3, sitk.sitkIdentity),
            metrics={"error": str(exc), "initial_mi": float(initial_mi)},
            accepted=False, method="simpleitk_failed",
            elapsed_sec=time.time() - t0,
        )

    final_mi = reg.GetMetricValue()
    n_iters = reg.GetOptimizerIteration()
    elapsed = time.time() - t0
    accepted = final_mi <= MI_QUALITY_THRESHOLD
    log.info("SimpleITK rigid: initial MI %.4f -> final MI %.4f (%d iter, %.1fs) %s",
             initial_mi, final_mi, n_iters, elapsed,
             "OK" if accepted else "REJECT (below threshold)")
    return RegistrationResult(
        resampled=current,           # caller resamples with the right interpolator
        transform=final_transform,
        metrics={
            "initial_mi": float(initial_mi),
            "final_mi": float(final_mi),
            "n_iterations": int(n_iters),
            "shrink_factors": shrink_factors,
            "smoothing_sigmas": smoothing_sigmas,
            "transform_params": list(final_transform.GetParameters()),
        },
        accepted=accepted,
        method="simpleitk",
        elapsed_sec=elapsed,
    )


def register_to_current_grid(current: sitk.Image,
                               baseline: sitk.Image,
                               modality: str = "flair",
                               ) -> RegistrationResult:
    """Register ``current`` to ``baseline`` (via SimpleITK rigid), then
    resample the BASELINE into the current's 1 mm-iso grid using the
    inverse transform. The returned ``resampled`` is the baseline in
    current space; ``current_iso`` is the current at 1 mm iso. This
    preserves the current study's FOV (no cerebellum / vertex crop) and
    keeps slice numbering aligned with the radiologist's source PACS
    scroll."""
    base_iso = _resample_to_iso(baseline)
    cur_iso  = _resample_to_iso(current)
    if base_iso.GetSize() != baseline.GetSize():
        log.info("downsampled baseline %s @ %.2fmm -> %s @ %.2fmm",
                 baseline.GetSize(), baseline.GetSpacing()[0],
                 base_iso.GetSize(), base_iso.GetSpacing()[0])
    if cur_iso.GetSize() != current.GetSize():
        log.info("downsampled current  %s @ %.2fmm -> %s @ %.2fmm",
                 current.GetSize(), current.GetSpacing()[0],
                 cur_iso.GetSize(), cur_iso.GetSpacing()[0])

    result = _sitk_rigid(cur_iso, base_iso)
    interp = _interpolator_for(modality)
    try:
        baseline_in_cur = sitk.Resample(
            base_iso, cur_iso, result.transform.GetInverse(), interp,
            0.0, base_iso.GetPixelID(),
        )
    except Exception as exc:
        log.warning("baseline→current resample failed: %s", exc)
        result.accepted = False
        baseline_in_cur = base_iso

    # Defensive empty-resample check: if the baseline ended up entirely
    # outside the current FOV (catastrophic transform), fall back to
    # identity so the viewer at least shows something coherent.
    try:
        n_nonzero = int(np.count_nonzero(sitk.GetArrayFromImage(baseline_in_cur)))
        total = int(np.prod(baseline_in_cur.GetSize()))
        if total > 0 and n_nonzero / total < 0.02:
            log.warning("registered baseline→current is %.2f%% non-zero — "
                        "falling back to identity resample",
                        100 * n_nonzero / total)
            baseline_in_cur = sitk.Resample(
                base_iso, cur_iso, sitk.Transform(), interp, 0.0,
                base_iso.GetPixelID(),
            )
            result.metrics["fallback_identity"] = True
            result.accepted = False
    except Exception as exc:
        log.warning("baseline→current sanity check failed: %s", exc)

    result.resampled = baseline_in_cur
    result.current_iso = cur_iso
    result.baseline_for_subtract = baseline_in_cur
    return result


def apply_to_current_grid(current: sitk.Image,
                           baseline: sitk.Image,
                           transform: sitk.Transform,
                           modality: str = "swi",
                           ) -> RegistrationResult:
    """Reuse a transform from another modality (FLAIR is the typical
    master) to align ``baseline`` into ``current``'s grid without
    running an independent rigid optimization. Because both modalities
    were acquired in the same scanner session per study, a rigid
    transform fit on FLAIR also aligns the corresponding SWI
    (modulo any small inter-sequence patient motion). This is far more
    robust than registering SWI directly — SWI has sparse anatomic
    signal that breaks MI-based optimization."""
    t0 = time.time()
    base_iso = _resample_to_iso(baseline)
    cur_iso  = _resample_to_iso(current)
    interp = _interpolator_for(modality)
    try:
        baseline_in_cur = sitk.Resample(
            base_iso, cur_iso, transform.GetInverse(), interp,
            0.0, base_iso.GetPixelID(),
        )
        ok = True
    except Exception as exc:
        log.warning("apply_to_current_grid resample failed: %s", exc)
        baseline_in_cur = base_iso
        ok = False
    elapsed = time.time() - t0
    log.info("applied master transform to %s: baseline -> current grid (%.1fs) %s",
             modality, elapsed, "OK" if ok else "FAIL")
    res = RegistrationResult(
        resampled=baseline_in_cur,
        transform=transform,
        metrics={"method": "reused_master_transform"},
        accepted=ok,
        method="reused_from_flair",
        elapsed_sec=elapsed,
        baseline_for_subtract=baseline_in_cur,
        current_iso=cur_iso,
    )
    return res


def _ants_rigid(current: sitk.Image, baseline: sitk.Image,
                ) -> Optional[RegistrationResult]:
    """ANTs Rigid via antspyx — returns None if antspyx isn't installed
    or the call fails."""
    try:
        import ants  # type: ignore
    except ImportError:
        log.info("antspyx not installed; skipping ANTs fallback")
        return None
    t0 = time.time()
    try:
        # antspyx <-> SimpleITK conversion via numpy + spacing/origin/direction
        def _sitk_to_ants(img: sitk.Image) -> "ants.ANTsImage":
            arr = sitk.GetArrayFromImage(img).astype(np.float32)
            # ANTs convention: (x, y, z) ordering; SimpleITK arrays are (z, y, x)
            arr = np.transpose(arr, (2, 1, 0))
            ai = ants.from_numpy(arr,
                                  spacing=tuple(img.GetSpacing()),
                                  origin=tuple(img.GetOrigin()),
                                  direction=np.asarray(img.GetDirection()).reshape(3, 3))
            return ai

        def _ants_to_sitk(ai: "ants.ANTsImage") -> sitk.Image:
            arr = ai.numpy().astype(np.float32)
            arr = np.transpose(arr, (2, 1, 0))
            out = sitk.GetImageFromArray(arr)
            out.SetSpacing(tuple(float(s) for s in ai.spacing))
            out.SetOrigin(tuple(float(s) for s in ai.origin))
            out.SetDirection(tuple(float(d) for d in np.asarray(ai.direction).ravel()))
            return out

        cur_a = _sitk_to_ants(current)
        base_a = _sitk_to_ants(baseline)
        reg = ants.registration(
            fixed=base_a, moving=cur_a,
            type_of_transform="Rigid",
            metric="MI",
            verbose=False,
        )
        warped = _ants_to_sitk(reg["warpedmovout"])
        elapsed = time.time() - t0
        # ANTs doesn't return a final MI score directly; compute via SimpleITK
        eval_reg = sitk.ImageRegistrationMethod()
        eval_reg.SetMetricAsMattesMutualInformation(64)
        eval_reg.SetMetricSamplingPercentage(0.25, seed=42)
        eval_reg.SetMetricSamplingStrategy(eval_reg.RANDOM)
        eval_reg.SetInterpolator(sitk.sitkLinear)
        eval_reg.SetInitialTransform(sitk.Transform(3, sitk.sitkIdentity))
        final_mi = eval_reg.MetricEvaluate(
            sitk.Cast(baseline, sitk.sitkFloat32),
            sitk.Cast(warped, sitk.sitkFloat32),
        )
        accepted = final_mi <= MI_QUALITY_THRESHOLD
        log.info("ANTs Rigid: final MI %.4f (%.1fs) %s",
                 final_mi, elapsed, "OK" if accepted else "REJECT")
        return RegistrationResult(
            resampled=warped,
            transform=sitk.Transform(3, sitk.sitkIdentity),  # ANTs stored its own warps
            metrics={"final_mi": float(final_mi),
                     "ants_fwdtransforms": [str(p) for p in reg.get("fwdtransforms", [])]},
            accepted=accepted,
            method="ants",
            elapsed_sec=elapsed,
        )
    except Exception as exc:
        log.warning("ANTs registration failed: %s", exc, exc_info=True)
        return None


def register_rigid(current: sitk.Image,
                    baseline: sitk.Image,
                    modality: str = "flair",
                    ) -> RegistrationResult:
    """Rigid 3D align ``current`` to ``baseline`` and resample.

    Returns ``RegistrationResult`` whose ``resampled`` is in baseline
    space with appropriate interpolation.

    Sequence:
      1. SimpleITK rigid → if final MI passes threshold, resample with
         per-modality interpolator and return.
      2. Else if antspyx available AND ANTs fallback not disabled, retry
         with ANTs `Rigid + MI`. Use whichever method achieves a better
         final MI.
      3. Else return the SimpleITK result with `accepted=False` so
         downstream can flag it.
    """
    # Downsample both to 1 mm iso first. The original-resolution images
    # are unused downstream — ARIA reading happens at 1 mm and registration
    # at native ~0.23 mm overruns memory on multi-hundred-MB SWI volumes.
    base_iso = _resample_to_iso(baseline)
    cur_iso  = _resample_to_iso(current)
    if base_iso.GetSize() != baseline.GetSize():
        log.info("downsampled baseline %s @ %.2fmm -> %s @ %.2fmm",
                 baseline.GetSize(), baseline.GetSpacing()[0],
                 base_iso.GetSize(), base_iso.GetSpacing()[0])
    if cur_iso.GetSize() != current.GetSize():
        log.info("downsampled current  %s @ %.2fmm -> %s @ %.2fmm",
                 current.GetSize(), current.GetSpacing()[0],
                 cur_iso.GetSize(), cur_iso.GetSpacing()[0])

    result = _sitk_rigid(cur_iso, base_iso)
    interp = _interpolator_for(modality)
    if result.transform is not None:
        try:
            result.resampled = sitk.Resample(
                cur_iso, base_iso, result.transform, interp,
                0.0, cur_iso.GetPixelID(),
            )
        except Exception as exc:
            log.warning("SimpleITK Resample failed: %s", exc)
            result.accepted = False
    # Hand the downsampled baseline back so the caller's subtract step
    # is on a matching grid.
    result.baseline_for_subtract = base_iso

    if result.accepted or DISABLE_ANTS_FALLBACK:
        return result

    log.info("SimpleITK rigid below threshold (%.4f > %.4f); trying ANTs",
             result.metrics.get("final_mi", 0.0), MI_QUALITY_THRESHOLD)
    ants_result = _ants_rigid(cur_iso, base_iso)
    if ants_result is not None:
        ants_result.baseline_for_subtract = base_iso
    if ants_result is None:
        return result
    sitk_mi = result.metrics.get("final_mi", 0.0)
    ants_mi = ants_result.metrics.get("final_mi", 0.0)
    # Only switch to ANTs if it actually clears the quality bar. A
    # marginally-better-but-still-rejected ANTs MI is not worth taking,
    # because ANTs' rejected output can be much worse than SimpleITK's
    # near-identity fallback (observed: ANTs warpedmovout for cross-
    # vendor SWI was 99.9% empty even though MI was slightly better).
    if ants_result.accepted and ants_mi < sitk_mi:
        log.info("ANTs improved MI %.4f -> %.4f (accepted); using ANTs",
                 sitk_mi, ants_mi)
        return ants_result
    log.info("ANTs not better-and-accepted (MI=%.4f acc=%s vs sitk=%.4f); "
             "keeping SimpleITK fallback",
             ants_mi, ants_result.accepted, sitk_mi)
    # Final safety net: if both methods produced a transform that maps
    # the current image entirely outside the baseline grid (resampled
    # almost all zeros), fall back to an identity resample. The
    # radiologist at least gets the anatomic context; the subtraction is
    # known to be unreliable (already flagged via accepted=False).
    try:
        n_nonzero = int(np.count_nonzero(sitk.GetArrayFromImage(result.resampled)))
        total = int(np.prod(result.resampled.GetSize()))
        if total > 0 and n_nonzero / total < 0.02:
            log.warning("registered resample is %.2f%% non-zero — falling "
                        "back to identity resample so the viewer shows "
                        "anatomy", 100 * n_nonzero / total)
            identity = sitk.Resample(cur_iso, base_iso, sitk.Transform(),
                                      interp, 0.0, cur_iso.GetPixelID())
            result.resampled = identity
            result.metrics["fallback_identity"] = True
    except Exception as exc:
        log.warning("degenerate-resample check failed: %s", exc)
    return result
