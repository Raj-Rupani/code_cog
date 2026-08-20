"""Convert each cleaned World Bank row into a precise searchable document."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import pandas as pd


@dataclass(frozen=True)
class Document:
    text: str
    country: str
    country_code: str
    year: int
    indicator: str
    source: str
    value: float

    def metadata(self) -> dict[str, object]:
        return asdict(self) | {"text": self.text}


def build_documents(data: pd.DataFrame) -> list[Document]:
    """Build one document per row so citations map directly to source rows."""
    documents = []
    for row in data.to_dict("records"):
        documents.append(Document(
            text=(f"Country: {row['country_name']}\nCountry Code: {row['country_code']}\nYear: {int(row['year'])}\n"
                   f"Indicator: {row['indicator_name']}\nIndicator Code: {row['indicator_code']}\nValue: {float(row['value']):.2f}\nSource: World Bank API"),
            country=str(row["country_name"]), country_code=str(row["country_code"]), year=int(row["year"]),
            indicator=str(row["indicator_name"]), source="World Bank API", value=float(row["value"]),
        ))
    return documents