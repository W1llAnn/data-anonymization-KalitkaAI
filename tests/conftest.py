"""Общие фикстуры тестов."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

# Тесты не зависят от локального `.env` и переменных окружения разработчика: модель включают
# только те тесты, что задают путь сами, ключи — фикстуры. Ставится до импорта `anongw.app`:
# модуль создаёт приложение при импорте, и `.env` из примера с заглушками ключей (кириллица)
# обрывал бы сборку тестов.
os.environ.update(
    ANONGW_NER_MODEL_PATH="",
    ANONGW_SERVICE_API_KEY="dev-service-key",
    ANONGW_MODEL_API_KEY="dev-model-key",
)

from anongw.app import create_app  # noqa: E402

TEST_SERVICE_KEY = "test-service-key"


@pytest.fixture
async def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AsyncIterator[AsyncClient]:
    """Клиент сервиса без живой модели: конвейер доходит до upstream → 502.

    Файлы и схема проверяются до модели, поэтому 400-ветки тестируются здесь;
    полные e2e-сценарии — integration-фикстура с mock-LLM. База соответствий —
    во временном каталоге.
    """
    monkeypatch.setenv("ANONGW_MAPPING_DB_PATH", str(tmp_path / "mapping.db"))
    monkeypatch.setenv("ANONGW_MODEL_BASE_URL", "http://127.0.0.1:9")  # порт без сервиса
    monkeypatch.setenv("ANONGW_SERVICE_API_KEY", TEST_SERVICE_KEY)
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {TEST_SERVICE_KEY}"},
    ) as http:
        yield http
