"""Data loading utilities for the raw UCI Student Performance CSV files."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Dict

import pandas as pd

from src.config import (
    CATEGORICAL_COLUMNS,
    EXPECTED_COLUMNS,
    NUMERIC_COLUMNS,
    RAW_FILES,
)


def _parse_wrapped_semicolon_csv(file_path: Path) -> pd.DataFrame:
    """Load a raw UCI CSV file without modifying the source file.

    The raw files in ``data/raw/`` contain an unquoted semicolon-delimited header
    followed by data lines wrapped in outer double quotes with doubled inner
    quotes (e.g. ``"GP;""F"";18;..."``). This parser unwraps each line cleanly
    in memory before building the DataFrame.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    with file_path.open("r", encoding="utf-8") as handle:
        raw_lines = [line.rstrip("\r\n") for line in handle if line.strip()]

    if not raw_lines:
        raise ValueError(f"Dataset file is empty: {file_path}")

    header = next(csv.reader(io.StringIO(raw_lines[0]), delimiter=";", quotechar='"'))
    if header != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected schema in {file_path.name}. "
            f"Expected {EXPECTED_COLUMNS}, got {header}"
        )

    parsed_rows = []
    for line_num, line in enumerate(raw_lines[1:], start=2):
        if line.startswith('"') and line.endswith('"'):
            normalized = line[1:-1].replace('""', '"')
        else:
            normalized = line

        row = next(csv.reader(io.StringIO(normalized), delimiter=";", quotechar='"'))
        if len(row) != len(header):
            raise ValueError(
                f"Malformed row {line_num} in {file_path.name}: "
                f"expected {len(header)} fields, got {len(row)}"
            )
        parsed_rows.append(row)

    df = pd.DataFrame(parsed_rows, columns=header)

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("string").str.strip()

    return df


def load_raw_dataset(subject: str) -> pd.DataFrame:
    """Load either the ``'math'`` or ``'por'`` raw dataset."""
    if subject not in RAW_FILES:
        raise ValueError(f"Unknown subject '{subject}'. Choose from {list(RAW_FILES)}")
    return _parse_wrapped_semicolon_csv(RAW_FILES[subject])


def load_all_raw_datasets() -> Dict[str, pd.DataFrame]:
    """Load both Mathematics and Portuguese raw datasets separately."""
    return {subject: load_raw_dataset(subject) for subject in RAW_FILES}
