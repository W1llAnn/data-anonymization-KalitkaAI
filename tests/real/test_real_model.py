"""Полный сценарий с реальной моделью Kalitka (ТЗ п.10, Р6; маркер `real`).

Запуск (ключи и адрес даёт подписка Kalitka):
    set ANONGW_REAL_MODEL_BASE_URL=https://api.kalitka.../v1
    set ANONGW_REAL_MODEL_API_KEY=sk-...
    set ANONGW_REAL_MODEL_NAME=qwen-max
    pytest -q -m real

Без переменных окружения тесты пропускаются — в CI не выполняются.
Ключи из env в репозиторий и логи не попадают.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import AsyncIterator

import pytest
import uvicorn

_REAL_BASE_URL = os.environ.get("ANONGW_REAL_MODEL_BASE_URL", "")
_REAL_MODEL = os.environ.get("ANONGW_REAL_MODEL_NAME", "")

pytestmark = [
    pytest.mark.real,
    pytest.mark.skipif(
        not _REAL_BASE_URL or not _REAL_MODEL,
        reason="ANONGW_REAL_MODEL_BASE_URL / ANONGW_REAL_MODEL_NAME не заданы",
    ),
]


@pytest.fixture
async def real_service(monkeypatch: pytest.MonkeyPatch, tmp_path) -> AsyncIterator[str]:
    """Сервис на сетевом порту с РЕАЛЬНОЙ моделью в роли upstream."""

    from anongw.app import create_app
    from tests.conftest import TEST_SERVICE_KEY

    monkeypatch.setenv("ANONGW_MAPPING_DB_PATH", str(tmp_path / "mapping.db"))
    monkeypatch.setenv("ANONGW_MODEL_BASE_URL", _REAL_BASE_URL)
    monkeypatch.setenv("ANONGW_MODEL_API_KEY", os.environ["ANONGW_REAL_MODEL_API_KEY"])
    monkeypatch.setenv("ANONGW_SERVICE_API_KEY", TEST_SERVICE_KEY)

    app = create_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="critical")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("сервис не поднялся")
    port = server.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=5.0)


def test_full_scenario_with_real_model(real_service: str) -> None:
    """Полный сценарий ТЗ: запрос с ПДн → маркеры у модели → восстановление клиенту."""
    from openai import OpenAI

    from tests.conftest import TEST_SERVICE_KEY

    client = OpenAI(base_url=f"{real_service}/v1", api_key=TEST_SERVICE_KEY, max_retries=1)

    response = client.responses.create(
        model=_REAL_MODEL,
        input="Кратко подтверди одной фразой, что письмо получено "
        "от Ивану Петрову, тел. +7 916 253-47-81",
    )
    text = response.output[0].content[0].text

    assert text, "пустой ответ реальной модели"
    assert "PERSON_1" in text, f"модель не увидела маркер: {text!r}"
    assert "Ивану Петрову" not in text and "+7 916 253-47-81" not in text

    restored = OpenAI(base_url=f"{real_service}/v1", api_key=TEST_SERVICE_KEY, max_retries=1)
    answer = restored.responses.create(
        model=_REAL_MODEL,
        input="PERSON_1",
        headers={"x-anongw-restore": "true"},
    )
    restored_text = answer.output[0].content[0].text
    assert "Ивану Петрову" in restored_text
