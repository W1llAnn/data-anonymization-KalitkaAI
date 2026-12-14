"""Настройки сервиса: оба ключа уходят в HTTP-заголовок (T-065)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from anongw.config import Settings

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["ANONGW_SERVICE_API_KEY", "ANONGW_MODEL_API_KEY"])
def test_key_must_be_ascii(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Кириллическая заглушка из .env.example: раньше сервис стартовал и падал с 500 на запросе."""
    monkeypatch.setenv(name, "заменить-на-ключ")

    with pytest.raises(ValidationError, match=f"{name}.*ASCII"):
        Settings()


def test_ascii_keys_are_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANONGW_SERVICE_API_KEY", "local-key_42")
    monkeypatch.setenv("ANONGW_MODEL_API_KEY", "sk-abc-123")

    settings = Settings()

    assert (settings.service_api_key, settings.model_api_key) == ("local-key_42", "sk-abc-123")
