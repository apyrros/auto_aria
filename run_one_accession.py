#!/usr/bin/env python3
"""Process a single ARIA accession in an isolated process.

Workaround for ARIA 14: ``worker.py --reprocess`` and multi-study
inline runs SIGKILL when the same Python process registers more than
one large MR volume in a row. Calling this script per-accession from a
shell loop keeps each call in its own short-lived process.

Usage:
  python run_one_accession.py <accession> <study_uid> <patient_id> <study_date>
"""
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aria_pipeline import process_aria_study
from config_aria import JSON_DIR


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__, file=sys.stderr)
        return 64
    acc, uid, pt, sd = sys.argv[1:]
    try:
        report = process_aria_study(acc, uid, pt, sd)
    except Exception as exc:
        print(f"FAIL {acc}: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    out = JSON_DIR / f"{acc}_aria_report.json"
    out.write_text(json.dumps(report, indent=2, default=str))
    pm = report.get("per_modality") or {}
    summary_bits = []
    for k in ("flair_3d", "swi_mag"):
        v = pm.get(k) or {}
        st = v.get("status", "—")
        ab = (v.get("abnormality") or {}).get("abnormal")
        ab_str = " ABNORMAL" if ab is True else ""
        summary_bits.append(f"{k}={st}{ab_str}")
    print(f"OK {acc}: " + "; ".join(summary_bits))
    return 0


if __name__ == "__main__":
    sys.exit(main())
