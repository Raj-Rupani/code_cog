"""Fetch and clean the assessment dataset, then optionally generate a summary."""

import logging
import shutil

from src.config import ROOT_DIR, settings
from src.llm.summary import generate_dataset_summary
from src.world_bank.client import WorldBankClient
from src.world_bank.data_processor import save_cleaned_data, clean_indicator_data

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def main() -> None:
    countries = ["IN", "KE", "BR", "ID", "NG"]
    records = WorldBankClient().fetch_indicator(countries, "NY.GDP.PCAP.CD", 2015, 2023)
    data = clean_indicator_data(records)
    save_cleaned_data(data, settings.data_path)
    print(f"Fetched {len(data)} rows for {data['country_code'].nunique()} countries and years {data['year'].min()}-{data['year'].max()}")
    output_copy = ROOT_DIR / "outputs" / "gdp_per_capita.csv"
    output_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(settings.data_path, output_copy)
    try:
        summary = generate_dataset_summary(data)
        (ROOT_DIR / "outputs" / "sample_llm_summary.txt").write_text(summary + "\n", encoding="utf-8")
        print(f"\nLLM summary:\n{summary}")
    except Exception as exc:
        logging.getLogger(__name__).warning("Dataset saved, but Ollama summary was not generated: %s", exc)


if __name__ == "__main__":
    main()