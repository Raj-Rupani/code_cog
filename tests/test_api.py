import pytest

from src.api.main import QueryRequest, health


def test_health_endpoint():
    assert health() == {"status": "ok"}


def test_query_validation_rejects_short_question():
    with pytest.raises(ValueError):
        QueryRequest(question="?")