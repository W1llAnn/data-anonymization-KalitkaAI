"""Ответ вне потока проходит клиенту целиком (ТЗ п.3; регистр ответа не обрезается).

Внешняя модель отвечает объектом Responses API: рассуждения, отказ, второе
сообщение, вызов функции, неизвестный тип элемента, расширенный usage.
Раньше клиент получал только первый output_text первого сообщения.
"""

from __future__ import annotations

import copy
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from anongw.app import create_app
from anongw.contracts import UpstreamError
from anongw.upstream.client import HttpxUpstreamClient

pytestmark = pytest.mark.unit

_KEY = "test-service-key"

_UPSTREAM_RESPONSE: dict = {
    "id": "resp_upstream_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "mock-echo",
    "output": [
        {
            "id": "rs_1",
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "Речь о PERSON_1"}],
            "encrypted_content": "opaque-blob",
        },
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "refusal", "refusal": "Личные данные PERSON_1 не называю"}],
        },
        {
            "id": "msg_2",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "text": "Написал PERSON_1 письмо",
                    "annotations": [
                        {"type": "url_citation", "url": "https://example.com", "title": "Источник"}
                    ],
                }
            ],
        },
        {
            "id": "fc_1",
            "type": "function_call",
            "call_id": "call_1",
            "name": "create_task",
            "arguments": '{"title": "Позвонить PERSON_1", "priority": 1}',
            "status": "completed",
        },
        {"id": "ws_1", "type": "web_search_call", "status": "completed"},
    ],
    "usage": {"input_tokens": 5, "output_tokens": 7, "total_tokens": 12, "cached_tokens": 0},
    "temperature": 0.3,
    "metadata": {"source": "upstream"},
}


@pytest.fixture
async def upstream(monkeypatch: pytest.MonkeyPatch, tmp_path) -> dict:
    """Внешняя модель, всегда отвечающая _UPSTREAM_RESPONSE (и запоминающая payload)."""
    seen: dict = {}

    async def create_response(self, payload: dict) -> dict:
        seen["payload"] = payload
        return _UPSTREAM_RESPONSE

    monkeypatch.setenv("ANONGW_MAPPING_DB_PATH", str(tmp_path / "mapping.db"))
    monkeypatch.setenv("ANONGW_SERVICE_API_KEY", _KEY)
    monkeypatch.setattr(HttpxUpstreamClient, "create_response", create_response)
    return seen


@pytest.fixture
async def passthrough_client(upstream: dict) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(
        transport=ASGITransport(app=create_app()),
        base_url="http://test",
        headers={"Authorization": f"Bearer {_KEY}"},
    ) as http:
        yield http


async def test_response_passed_through_unchanged(passthrough_client: AsyncClient) -> None:
    """Режим А: объект внешней модели — как есть: id, порядок элементов, usage, метаданные."""
    response = await passthrough_client.post(
        "/v1/responses", json={"model": "mock-echo", "input": "Иван Петров прислал документ"}
    )

    assert response.status_code == 200
    assert response.json() == _UPSTREAM_RESPONSE


async def test_restore_touches_only_text_fields(passthrough_client: AsyncClient) -> None:
    """Режим Б: восстанавливаются тексты рассуждений, отказ, текст сообщения и аргументы
    вызова; аннотации, непрозрачные поля и неизвестные элементы — без изменений."""
    await passthrough_client.post(
        "/v1/responses", json={"model": "mock-echo", "input": "Иван Петров прислал документ"}
    )
    response = await passthrough_client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "PERSON_1"},
        headers={"x-anongw-restore": "true"},
    )

    data = response.json()

    # Ответ внешней модели, где заменены только текстовые поля
    expected = copy.deepcopy(_UPSTREAM_RESPONSE)
    expected["output"][0]["summary"][0]["text"] = "Речь о Иван Петров"
    expected["output"][1]["content"][0]["refusal"] = "Личные данные Иван Петров не называю"
    expected["output"][2]["content"][0]["text"] = "Написал Иван Петров письмо"
    expected["output"][3]["arguments"] = '{"title": "Позвонить Иван Петров", "priority": 1}'
    assert data == expected
    assert "PERSON_1" not in response.text


async def test_upstream_failure_is_502_not_passthrough(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Отказ внешней модели не превращается в «успешный» ответ с чужим телом."""

    async def create_response(self, payload: dict) -> dict:
        raise UpstreamError("Ошибка внешней модели: 500")

    monkeypatch.setenv("ANONGW_MAPPING_DB_PATH", str(tmp_path / "mapping.db"))
    monkeypatch.setenv("ANONGW_SERVICE_API_KEY", _KEY)
    monkeypatch.setattr(HttpxUpstreamClient, "create_response", create_response)
    async with AsyncClient(
        transport=ASGITransport(app=create_app()),
        base_url="http://test",
        headers={"Authorization": f"Bearer {_KEY}"},
    ) as http:
        response = await http.post("/v1/responses", json={"model": "m", "input": "текст"})

    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_error"
