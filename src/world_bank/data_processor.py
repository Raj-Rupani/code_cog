"""Transform World Bank observations into a tidy, validated DataFrame."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

LOGGER = logging.getLogger(__name__)
EXPECTED_COLUMNS = ["country_code", "country_name", "year", "indicator_code", "indicator_name", "value"]
ISO3_TO_ISO2 = {"IND": "IN", "KEN": "KE", "BRA": "BR", "IDN": "ID", "NGA": "NG"}


def clean_indicator_data(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Normalize observations, remove unusable/null values, and deduplicate rows."""
    if not records:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)
    def nested_value(row: dict[str, Any], key: str, field: str) -> Any:
        nested = row.get(key)
        return nested.get(field) if isinstance(nested, dict) else None

    normalized = pd.DataFrame([
        {
            "country_code": row.get("countryiso3code") or nested_value(row, "country", "id"),
            "country_name": nested_value(row, "country", "value"),
            "year": row.get("date"),
            "indicator_code": nested_value(row, "indicator", "id"),
            "indicator_name": nested_value(row, "indicator", "value"),
            "value": row.get("value"),
        }
        for row in records
    ], columns=EXPECTED_COLUMNS)
    normalized["year"] = pd.to_numeric(normalized["year"], errors="coerce")
    normalized["value"] = pd.to_numeric(normalized["value"], errors="coerce")
    normalized = normalized.dropna(subset=["country_code", "year", "value"])
    normalized["country_code"] = normalized["country_code"].astype(str).str.upper().replace(ISO3_TO_ISO2)
    normalized["year"] = normalized["year"].astype(int)
    normalized = normalized.drop_duplicates(subset=["country_code", "year"], keep="last")
    return normalized.sort_values(["country_code", "year"]).reset_index(drop=True)[EXPECTED_COLUMNS]


def save_cleaned_data(data: pd.DataFrame, path: Path) -> None:
    """Validate and save tidy data as UTF-8 CSV."""
    missing = set(EXPECTED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Cannot save an empty cleaned dataset")
    path.parent.mkdir(parents=True, exist_ok=True)
    data[EXPECTED_COLUMNS].to_csv(path, index=False)
    LOGGER.info("Saved %s rows to %s", len(data), path)