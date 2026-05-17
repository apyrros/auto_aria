"""
auto_aria — polling daemon.

Loop:
  - every POLL_INTERVAL: list new ARIA studies in the last
    QUERY_BACK_DAYS that aren't in processed.txt / failed.txt;
  - for each, process via aria_pipeline.process_aria_study;
  - persist the JSON report; mark processed (or failed).
  - once a day, rotate cached NIfTIs older than NIFTI_RETENTION_DAYS,
    keeping pinned baselines.

CLI:
  python worker.py                      # main loop
  python worker.py --reprocess <acc>    # delete from processed.txt and
                                          re-queue once
  python worker.py --backfill <days>    # process all ARIA studies in
                                          the last N days regardless of
                                          processed.txt (idempotent)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from typing import Set

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.logging_config import setup_logging

from aria_pipeline import (
    load_baselines,
    process_aria_study,
    query_aria_studies,
)
from config_aria import (
    APP_DIR,
    CLEANUP_INTERVAL_HOURS,
    DICOM_DIR,
    JSON_DIR,
    MIN_STUDY_AGE_MIN,
    NIFTI_DIR,
    NIFTI_RETENTION_DAYS,
    POLL_INTERVAL,
    QUERY_BACK_DAYS,
    VIS_DIR,
)

setup_logging("auto_aria")
log = logging.getLogger("AutoAriaWorker")

PROCESSED_FILE = APP_DIR / "processed.txt"
FAILED_FILE    = APP_DIR / "failed.txt"
IN_PROGRESS    = APP_DIR / "in_progress.txt"


def _load_set(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    return {line.strip() for line in path.read_text().splitlines()
            if line.strip()}


def _append(path: Path, line: str) -> None:
    with path.open("a") as f:
        f.write(line + "\n")


def _set_in_progress(study_uid: str) -> None:
    IN_PROGRESS.write_text(study_uid + "\n")


def _clear_in_progress() -> None:
    IN_PROGRESS.write_text("")


def _is_study_aged_enough(study_date_yyyymmdd: str) -> bool:
    """Skip studies younger than MIN_STUDY_AGE_MIN min."""
    if not study_date_yyyymmdd or len(study_date_yyyymmdd) < 8:
        return True
    try:
        d = datetime.strptime(study_date_yyyymmdd[:8], "%Y%m%d")
    except ValueError:
        return True
    age_hours = (datetime.now() - d).total_seconds() / 3600.0
    return age_hours >= (MIN_STUDY_AGE_MIN / 60.0)


def _save_report(report: dict, acc: str) -> Path:
    out = JSON_DIR / f"{acc}_aria_report.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    return out


def process_one(study: dict) -> bool:
    acc = study["accession"]
    study_uid = study["study_uid"]
    patient_id = study.get("patient_id", "")
    study_date = study.get("study_date", "")
    if not _is_study_aged_enough(study_date):
        log.info("ACC %s: too fresh (study_date %s); will retry next cycle",
                 acc, study_date)
        return False

    _set_in_progress(study_uid)
    t0 = time.time()
    try:
        report = process_aria_study(acc, study_uid, patient_id, study_date)
        out = _save_report(report, acc)
        elapsed = time.time() - t0
        n_sub = sum(1 for m in (report.get("per_modality") or {}).values()
                    if m.get("status") == "subtraction_complete")
        log.info("ACC %s: report %s (%.1fs, %d subtractions, baseline=%s)",
                 acc, out.name, elapsed, n_sub, report.get("is_baseline"))
        _append(PROCESSED_FILE, study_uid)
        return True
    except Exception as exc:
        log.error("ACC %s: pipeline failed: %s", acc, exc, exc_info=True)
        _append(FAILED_FILE, f"{study_uid}\t{acc}\t{exc}")
        return False
    finally:
        _clear_in_progress()


def query_new_studies() -> list:
    processed = _load_set(PROCESSED_FILE)
    # FAILED also counts as "do not retry automatically" — operator can
    # use --reprocess
    failed = {line.split("\t", 1)[0] for line in
              _load_set(FAILED_FILE)}
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=QUERY_BACK_DAYS)).strftime("%Y%m%d")
    candidates = query_aria_studies(start, end)
    return [s for s in candidates
            if s["study_uid"] and s["study_uid"] not in processed
            and s["study_uid"] not in failed]


def cleanup_old_nifti() -> None:
    """Drop cached NIfTIs older than NIFTI_RETENTION_DAYS. Skip files
    referenced by any per-patient baseline (those stay forever)."""
    bm = load_baselines()
    pinned: Set[str] = set()
    for pt_bm in bm.values():
        for mod_bm in pt_bm.values():
            p = mod_bm.get("nifti_path")
            if p:
                pinned.add(str(Path(p).resolve()))

    cutoff = time.time() - NIFTI_RETENTION_DAYS * 86400
    deleted = 0
    for path in NIFTI_DIR.rglob("*.nii.gz"):
        if str(path.resolve()) in pinned:
            continue
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
                deleted += 1
        except Exception:
            continue
    # Also prune empty parent dirs
    for child in sorted([p for p in NIFTI_DIR.rglob("*") if p.is_dir()],
                        reverse=True):
        try:
            if not any(child.iterdir()):
                child.rmdir()
        except Exception:
            pass
    log.info("nifti cleanup: deleted %d files older than %d days (pinned %d baselines)",
             deleted, NIFTI_RETENTION_DAYS, len(pinned))


# -----------------------------------------------------------------------------
# Entry points
# -----------------------------------------------------------------------------

def main_loop() -> None:
    log.info("AutoAria worker starting (poll=%ss, days_back=%d, min_age=%dm)",
             POLL_INTERVAL, QUERY_BACK_DAYS, MIN_STUDY_AGE_MIN)
    log.info("APP_DIR=%s", APP_DIR)
    last_cleanup = time.time() - CLEANUP_INTERVAL_HOURS * 3600
    while True:
        try:
            studies = query_new_studies()
            if studies:
                log.info("found %d new ARIA studies", len(studies))
                for s in studies:
                    process_one(s)
            else:
                log.info("no new ARIA studies")
            # Periodic cleanup
            if time.time() - last_cleanup > CLEANUP_INTERVAL_HOURS * 3600:
                cleanup_old_nifti()
                last_cleanup = time.time()
        except Exception as exc:
            log.error("worker loop iteration failed: %s",
                      exc, exc_info=True)
        time.sleep(POLL_INTERVAL)


def reprocess(acc: str) -> int:
    """Remove ``acc`` from processed/failed; query its study_uid; run
    once."""
    # Find UID via a fresh query (any window — search broadly)
    from aria_pipeline import query_studies_by_patient, query_aria_studies
    # Simpler: re-list last 60 days
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=60)).strftime("%Y%m%d")
    studies = query_aria_studies(start, end)
    target = next((s for s in studies if s["accession"] == acc), None)
    if not target:
        log.error("--reprocess %s: not found in last 60 days; widen window",
                  acc)
        return 1
    # Strip from processed/failed
    for path in (PROCESSED_FILE, FAILED_FILE):
        if not path.exists():
            continue
        lines = [l for l in path.read_text().splitlines()
                 if target["study_uid"] not in l]
        path.write_text("\n".join(lines) + ("\n" if lines else ""))
    ok = process_one(target)
    return 0 if ok else 2


def backfill(days: int) -> int:
    end = datetime.now().strftime("%Y%m%d")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    studies = query_aria_studies(start, end)
    log.info("backfill: %d ARIA studies in last %d days", len(studies), days)
    n_ok = 0
    for s in studies:
        if process_one(s):
            n_ok += 1
    log.info("backfill done: %d/%d succeeded", n_ok, len(studies))
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reprocess", help="accession to re-process once",
                    default=None)
    ap.add_argument("--backfill", type=int, default=0,
                    help="process all ARIA studies in last N days")
    args = ap.parse_args()
    if args.reprocess:
        sys.exit(reprocess(args.reprocess))
    elif args.backfill:
        sys.exit(backfill(args.backfill))
    else:
        main_loop()
