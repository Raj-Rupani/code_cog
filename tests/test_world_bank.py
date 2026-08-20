from unittest.mock import Mock, patch

from src.world_bank.client import WorldBankClient


def test_fetch_indicator_handles_pagination():
    responses = [[{"pages": 2}, [{"date": "2015"}]], [{"pages": 2}, [{"date": "2016"}]]]
    with patch("src.world_bank.client.requests.get") as get:
        get.side_effect = [Mock(raise_for_status=Mock(), json=lambda value=value: value) for value in responses]
        rows = WorldBankClient(timeout=1).fetch_indicator(["IN"], "NY.GDP.PCAP.CD", 2015, 2023)
    assert [row["date"] for row in rows] == ["2015", "2016"]
    assert get.call_count == 2