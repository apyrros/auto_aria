# About `worker.py` and `aria_pipeline.py` PACS calls

The polling daemon (`worker.py`) and the C-FIND helpers inside
`aria_pipeline.py` import from a `shared/` package that lives outside
this repo (Orthanc + remote PACS C-MOVE infrastructure used by an
internal radiology-AI stack).

**To run the standalone upload server** (`app.py` → `/upload`) you do
not need any of this — the upload pipeline (`upload_pipeline.py`)
reuses only the registration / subtraction / scoring modules.

**To run the PACS worker**, port these `shared` helpers to your own
DICOMweb / proxy setup, or delete `worker.py` and the
`query_aria_studies`, `query_studies_by_patient`, `query_series_full`,
`pull_series`, `fetch_modality` functions in `aria_pipeline.py`.
