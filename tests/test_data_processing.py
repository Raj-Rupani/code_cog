from src.world_bank.data_processor import clean_indicator_data


def test_cleaning_drops_nulls_and_duplicates_and_sorts():
    records = [
        {"countryiso3code": "KE", "country": {"value": "Kenya"}, "date": "2023", "indicator": {"id": "GDP", "value": "GDP"}, "value": 200},
        {"countryiso3code": "IN", "country": {"value": "India"}, "date": "2015", "indicator": {"id": "GDP", "value": "GDP"}, "value": None},
        {"countryiso3code": "IN", "country": {"value": "India"}, "date": "2015", "indicator": {"id": "GDP", "value": "GDP"}, "value": 100},
    ]
    data = clean_indicator_data(records)
    assert list(data["country_code"]) == ["IN", "KE"]
    assert len(data) == 2
    assert list(data.columns) == ["country_code", "country_name", "year", "indicator_code", "indicator_name", "value"]