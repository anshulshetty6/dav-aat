"""Phase 2 pipeline runner: ingestion, audit, cleaning, EDA, and reporting."""

from __future__ import annotations

import json

from src.config import REPORTS_DIR, SUBJECT_LABELS
from src.data_loader import load_all_raw_datasets
from src.eda import generate_eda_report, run_all_eda
from src.preprocessing import (
    analyze_outliers_iqr,
    audit_dataset,
    save_cleaned_datasets,
)


def main() -> None:
    print("1. Loading raw datasets from data/raw/ (read-only)...")
    raw_datasets = load_all_raw_datasets()

    print("2. Auditing schema, missing values, duplicates, and descriptive stats...")
    audits = {
        subj: audit_dataset(df, SUBJECT_LABELS[subj])
        for subj, df in raw_datasets.items()
    }

    print("3. Running IQR and Z-score outlier diagnostics...")
    outliers = {
        subj: analyze_outliers_iqr(df) for subj, df in raw_datasets.items()
    }

    print("4. Exporting cleaned datasets to data/processed/...")
    cleaned_datasets = save_cleaned_datasets(raw_datasets)

    print("5. Generating EDA statistics and saving visualizations to outputs/graphs/...")
    eda_results = run_all_eda(cleaned_datasets)

    print("6. Writing EDA report to outputs/reports/eda_report.md...")
    report_path = generate_eda_report(audits, outliers, eda_results)

    # Save machine-readable summary for downstream verification
    summary_payload = {
        "audits": {
            subj: {
                k: v for k, v in aud.items() if k != "numeric_summary"
            }
            for subj, aud in audits.items()
        },
        "eda": eda_results,
    }
    summary_json = REPORTS_DIR / "eda_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print(f"Done. Report written to {report_path}")


if __name__ == "__main__":
    main()
