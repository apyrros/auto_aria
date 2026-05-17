# auto_aria — Longitudinal ARIA subtraction for amyloid-therapy brain MR

> ## ⚠ Demo / research code only — not for clinical use
>
> This repository is a **public demo** of an imaging-engineering technique.
> It is **not** a medical device, **not** FDA-cleared, **not** CE-marked,
> and **must not** be used for clinical decision-making, diagnosis, or
> treatment. Any output requires confirmation by a qualified radiologist
> reading the original DICOM source images on a validated PACS workstation.
>
> ## Personal project — not affiliated with any employer or institution
>
> This is a personal side project published under the MIT license. It is
> not a product, service, or endorsement of any employer, hospital,
> health system, or vendor. No protected health information (PHI), no
> patient identifiers, no internal IP addresses, no credentials, no
> production PACS endpoints, and no proprietary infrastructure are
> contained in this repository. The runtime data directories (`data/`,
> `json/`, `logs/`, `uploads/`, `visualizations/`) are intentionally
> empty and are kept out of version control by `.gitignore`.

A self-hosted pipeline that performs **baseline-anchored subtraction** of
3D FLAIR and SWI-magnitude brain MRI for monitoring **Amyloid-Related
Imaging Abnormalities** (ARIA) in patients on anti-amyloid antibody
therapy (lecanemab, donanemab, aducanumab).

![Example FLAIR subtraction — baseline, registered current, and diff](example.jpg)

*Example output: baseline FLAIR (left), current FLAIR registered into the
baseline grid (center), and the diff (right) with new FLAIR-hyperintense
signal highlighted in red — a candidate ARIA-E focus in the right frontal
lobe. Shown for illustration only.*

- **ARIA-E** (FLAIR-bright edema) is highlighted as a warm overlay on
  the FLAIR Δ.
- **ARIA-H** (SWI-dark microbleed / superficial siderosis) is sign-
  inverted upstream so it appears as a cool overlay on the SWI Δ —
  same "bright = new pathology" convention as FLAIR.

The pipeline registers current → baseline rigidly, normalizes
inter-scanner intensity differences, applies a high-pass filter to
suppress B0/B1 inhomogeneity, computes the voxelwise Δ over the shared
FOV, and surfaces both static PNG overviews and an interactive NiiVue
viewer with ruler, layer toggle, and per-modality colormaps.

| Modality | Pipeline | Δ convention | Default colormap |
|---|---|---|---|
| 3D FLAIR | rigid + iso resample + histogram match + high-pass | bright Δ = new ARIA-E | `redyell` |
| SWI magnitude | rigid + iso resample + histogram match + high-pass + sign flip | bright Δ = new microbleed | `cool` |

---

## Two ways to run

### 1. **Standalone — browser upload**
Open `http://localhost:8521/upload`, pick a baseline + current NIfTI
(or a zipped DICOM directory) per modality, submit. The server runs the
subtraction pipeline in-process and returns:
- 3-slice anatomy + Δ overlay PNG
- registration-quality side-by-side
- the derived NIfTI for download
- an interactive NiiVue viewer URL

No PACS, no patient state, nothing persisted beyond a per-job
visualization directory you can delete.

### 2. **PACS-integrated worker** (advanced, requires Orthanc)
A polling daemon that lives next to other radiology workers and:
- C-FINDs newly-arrived studies whose StudyDescription matches a
  configurable regex (default `\bARIA\b`),
- looks up prior ARIA studies for the same patient (PatientID),
- locks in the earliest study per modality as **BASELINE**,
- subtracts later studies against it,
- writes JSON reports + visualizations to a dashboard at port 8521.

Requires the same Orthanc + remote PACS C-MOVE infrastructure used by
the rest of the radiology-AI stack. Strip or replace `aria_pipeline.py`'s
PACS query functions if you're integrating with a different DICOMweb /
proxy setup.

---

## Series selection

Strict DICOM filters select **one** series per modality from each study:

- **3D FLAIR**: requires `MRAcquisitionType=3D` (or description hints
  like `3D` / `SPACE` / `CUBE` / `VISTA`), excludes 2D / post-contrast /
  MIP / processed. Tie-break prefers **axial** over reformatted
  coronal/sagittal stacks of the same isotropic acquisition.
- **SWI magnitude**: includes SWI / SWAN / Philips `sSWIp`; explicitly
  rejects phase (`_PHA`, `sSWIp p`), processed (`FILT_`, `minIP`,
  `MPR`), and image-type `PHASE`. Variant-rank prefers the raw
  magnitude (Philips `sSWIp m`) over the vendor-processed display
  (`AX SWI`) so baseline + current lock onto the same image type
  across studies.

Signed-zero-centered SWI inputs (e.g. some GE SWAN-derived BOLD
contrast) are automatically coerced to magnitude via `abs()` before
subtraction so the sign convention stays consistent.

---

## Registration

- SimpleITK rigid 3D, Mattes mutual information, 4-level multi-
  resolution pyramid.
- **GEOMETRY initializer** (image-center based) — robust on SWI's
  sparse anatomic signal, where the more common MOMENTS initializer
  catastrophically misaligns.
- Both volumes downsampled to 1 mm isotropic *before* registration
  with Gaussian pre-smoothing to anti-alias high-resolution Philips
  SWI (0.15 mm in-plane → 1 mm = 6.7× downsample).
- Registers into the **current's grid** so the radiologist reads
  follow-up anatomy at its native FOV and the cerebellum doesn't get
  cropped when the baseline's coverage differs.
- Optional `antspyx` fallback if SimpleITK is rejected and ANTs is
  installed (`pip install antspyx`).

---

## Abnormality scoring

A per-study report records:
- `pct_overlap_above` — % of the shared-FOV voxels whose Δ exceeds a
  modality-specific threshold (FLAIR: +200, SWI: +500),
- `n_focal_clusters` — connected components in the size of clinical
  interest (3–50 voxels at 1 mm³),
- `coverage_pct` — % of the current's brain that overlaps the
  baseline's FOV (low coverage = low-confidence comparison),
- `cohort_rank_pct` — percentile rank of this study's Δ within the
  on-disk cohort distribution.

ABNORMAL is flagged when the study's cohort rank ≥ 90th percentile.
For deployments with fewer than 5 prior studies, the cohort rank is
omitted and ABNORMAL is suppressed (no reference distribution yet).

---

## Quick start (standalone)

```bash
git clone <repo-url>
cd auto_aria

# Python 3.10+
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Start the upload server
python app.py
# → open http://localhost:8521/upload
```

### Required Python packages

- `numpy`, `scipy`, `SimpleITK`, `nibabel`
- `flask`, `gunicorn`
- `matplotlib` (PNG rendering)
- Optional: `antspyx` (registration fallback)

---

## Architecture

```
upload.html  ─┐
              │ POST /upload  →  process_uploaded_pair()
PACS worker ──┤                       │
   (optional) │     ┌─────────────────┴───────────────────┐
              │     │ series_select.py  pick best series  │
              │     │ aria_pipeline.py  fetch / orchestrate│
              │     │ registration.py   rigid + iso + AA   │
              │     │ subtraction.py    diff + hp + flag   │
              │     │ → derived_*.nii.gz, sub_*_slices.png │
              │     │ → sub_*_mip.png   (anatomy+overlay)  │
              │     └─────────────────────────────────────┘
              │
              └→ /viewer/<id>?modality=flair  (NiiVue)
```

---

## Operational caveats

- **Cross-vendor SWI** is the hardest case. Different scanner B0/B1
  inhomogeneity patterns survive even after histogram matching + high-
  pass. Cohort-percentile flagging compensates for the residual
  systematic bias. Manual side-by-side inspection in PACS remains the
  gold standard.
- **Brain masking via TotalSegmentator's `total` task is CT-only** —
  on MR it produces a 0-voxel mask. The pipeline defaults to no brain
  mask (`APPLY_BRAIN_MASK=0`). For tighter parenchyma-only display,
  integrate HD-BET or SynthStrip into `aria_pipeline.brain_mask_from_baseline_flair`.
- **Multi-study Python processes can SIGKILL** under aggressive
  memory watchdogs because SimpleITK + matplotlib peak at 5–10 GB per
  registration. The standalone upload runs each job in its own
  request-handler subprocess.

---

## License

MIT — see [LICENSE](LICENSE).

## Disclaimers

**Not a medical device.** This software is research / engineering
tooling. It has not been validated for clinical use, has no regulatory
clearance (FDA, CE, MHRA, PMDA, Health Canada, TGA, or otherwise), and
must not be used to diagnose, treat, monitor, or make clinical
decisions about any patient. Findings produced by the pipeline must
always be confirmed by a qualified radiologist reading the original
DICOM source images on a validated PACS workstation.

**Personal project.** This repository is a personal side project and
does not represent the views, products, services, or endorsements of
any employer, hospital, health system, academic institution, or
vendor. The author's affiliation with any organization should not be
inferred from this code being publicly available.

**No PHI, no internal infrastructure.** No protected health
information, no patient identifiers (MRN, accession, name, DOB, study
UID), no internal IP addresses, no hostnames, no credentials, and no
production PACS endpoints are present in this repository. The runtime
data directories ship empty.

**No warranty.** Provided "AS IS" under the MIT license. The authors
accept no liability for any use, misuse, or consequence of use of this
software. See [LICENSE](LICENSE).
