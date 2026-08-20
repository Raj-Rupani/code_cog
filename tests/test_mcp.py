import pytest

from unittest.mock import Mock, patch

import pandas as pd

from src.mcp.server import _validate_codes, compare_countries


def test_mcp_rejects_invalid_country_codes():
    with pytest.raises(ValueError):
        _validate_codes(["India"])


def test_mcp_normalizes_codes():
    assert _validate_codes(["in", "KE"]) == ["IN", "KE"]


def test_mcp_comparison_is_ranked():
    records = [
        {"countryiso3code": "IND", "country": {"value": "India"}, "date": "2023", "indicator": {"id": "GDP", "value": "GDP"}, "value": 200},
        {"countryiso3code": "KEN", "country": {"value": "Kenya"}, "date": "2023", "indicator": {"id": "GDP", "value": "GDP"}, "value": 300},
    ]
    with patch("src.mcp.server.WorldBankClient.fetch_indicator", return_value=records):
        result = compare_countries("GDP", ["IN", "KE"], 2023)
    assert [row["country_code"] for row in result] == ["KE", "IN"]