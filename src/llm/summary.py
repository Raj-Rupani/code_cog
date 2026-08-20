"""Deterministic facts plus an Ollama-written plain-language summary."""

from __future__ import annotations

import pandas as pd

from src.llm.ollama_client import OllamaClient


def calculate_facts(data: pd.DataFrame) -> dict[str, object]:
    """Calculate facts that the LLM may describe, without asking it to calculate."""
    if data.empty:
        raise ValueError("Cannot summarize an empty dataset")
    latest = data[data.year == data.year.max()].sort_values("value", ascending=False)
    first_last = data[data.year.isin([data.year.min(), data.year.max()])].pivot_table(index="country_code", columns="year", values="value", aggfunc="first")
    first_last["growth_percentage"] = ((first_last.iloc[:, 1] - first_last.iloc[:, 0]) / first_last.iloc[:, 0]) * 100
    growth = first_last.sort_values("growth_percentage", ascending=False)
    return {
        "latest_year": int(data.year.max()),
        "highest_latest": latest.iloc[0][["country_name", "country_code", "value"]].to_dict(),
        "largest_growth": {"country_code": growth.index[0], **growth.iloc[0].to_dict()},
        "country_year_values": data[["country_name", "country_code", "year", "value"]].to_dict("records"),
    }


def generate_dataset_summary(data: pd.DataFrame, client: OllamaClient | None = None) -> str:
    """Ask Ollama to explain only facts computed from the supplied cleaned data."""
    facts = calculate_facts(data)
    prompt = f"Facts computed from the cleaned World Bank dataset:\n{facts}\n\nWrite a concise plain-language summary. Use only these facts; do not invent numbers or sources."
    return (client or OllamaClient()).generate(prompt, system="You summarize supplied tabular facts. Never add information that is not in the supplied facts.")