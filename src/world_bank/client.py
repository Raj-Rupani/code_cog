"""Small, defensive client for the World Bank v2 API."""

from __future__ import annotations

import logging
from typing import Any

import requests

from src.config import settings

LOGGER = logging.getLogger(__name__)


class WorldBankError(RuntimeError):
    """Raised when the World Bank response cannot be used."""


class WorldBankClient:
    """Retrieve indicator observations while respecting API pagination."""

    def __init__(self, base_url: str | None = None, timeout: float | None = None) -> None:
        self.base_url = (base_url or settings.world_bank_base_url).rstrip("/")
        self.timeout = timeout if timeout is not None else settings.world_bank_timeout

    def fetch_indicator(self, country_codes: list[str], indicator: str, start_year: int, end_year: int) -> list[dict[str, Any]]:
        """Fetch all observations for the requested countries and years."""
        if not country_codes or start_year > end_year:
            raise ValueError("country_codes must be non-empty and start_year must not exceed end_year")

        params = {"format": "json", "per_page": 1000, "date": f"{start_year}:{end_year}"}
        url = f"{self.base_url}/country/{';'.join(code.upper() for code in country_codes)}/indicator/{indicator}"
        rows: list[dict[str, Any]] = []
        page = 1
        total_pages: int | None = None
        while total_pages is None or page <= total_pages:
            params["page"] = page
            LOGGER.info("Fetching World Bank page %s", page)
            try:
                response = requests.get(url, params=params, timeout=self.timeout)
                response.raise_for_status()
                payload = response.json()
            except (requests.RequestException, ValueError) as exc:
                raise WorldBankError(f"World Bank request failed: {exc}") from exc
            if not isinstance(payload, list) or len(payload) != 2 or not isinstance(payload[0], dict):
                raise WorldBankError("World Bank returned an unexpected response structure")
            metadata = payload[0]
            records = payload[1]
            if not isinstance(records, list):
                raise WorldBankError("World Bank response does not contain a data list")
            try:
                total_pages = int(metadata.get("pages", 1))
            except (TypeError, ValueError) as exc:
                raise WorldBankError("World Bank pagination metadata is invalid") from exc
            rows.extend(record for record in records if isinstance(record, dict))
            page += 1
        return rows