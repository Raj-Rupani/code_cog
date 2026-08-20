"""MCP tools exposing validated World Bank comparisons."""

from __future__ import annotations

from typing import Any

from src.world_bank.client import WorldBankClient
from src.world_bank.data_processor import clean_indicator_data

ALLOWED_INDICATOR = "NY.GDP.PCAP.CD"


def _validate_codes(codes: list[str]) -> list[str]:
    if not codes or any(len(code) != 2 or not code.isalpha() for code in codes):
        raise ValueError("country_codes must contain two-letter country codes")
    return [code.upper() for code in codes]


def get_indicator_data(countrycode: str, indicatorcode: str, startyear: int, endyear: int) -> list[dict[str, Any]]:
    """Return cleaned observations for one country and year range."""
    _validate_codes([countrycode])
    if startyear > endyear or startyear < 1960:
        raise ValueError("invalid year range")
    data = clean_indicator_data(WorldBankClient().fetch_indicator([countrycode], indicatorcode, startyear, endyear))
    if data.empty:
        raise ValueError("No World Bank data was found for the requested country and years")
    return data.to_dict("records")


def compare_countries(indicatorcode: str, country_codes: list[str], year: int) -> list[dict[str, Any]]:
    """Return one cleaned observation per requested country for a year."""
    _validate_codes(country_codes)
    if not 1960 <= year <= 2100:
        raise ValueError("invalid year")
    data = clean_indicator_data(WorldBankClient().fetch_indicator(country_codes, indicatorcode, year, year))
    if data.empty:
        raise ValueError("No World Bank data was found for the requested countries and year")
    return data.sort_values("value", ascending=False).to_dict("records")


# Keep the assessment's exact tool names while using readable Python names internally.
getindicatordata = get_indicator_data
comparecountries = compare_countries


try:
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("world-bank-tools")
    mcp.tool(name="getindicatordata")(getindicatordata)
    mcp.tool(name="comparecountries")(comparecountries)
except ImportError:
    mcp = None


def main() -> None:
    if mcp is None:
        raise RuntimeError("Install the mcp package to run the MCP server")
    mcp.run()


if __name__ == "__main__":
    main()