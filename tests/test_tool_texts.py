"""Тексты инструментов и схем — тоже промпт модели: наружу уходят маркеры (T-030).

Описания функций, описания и примеры в схеме параметров, схема формата ответа
раньше передавались внешней модели как есть — ПДн в них уходили открытым текстом.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from anongw.app import create_app
from anongw.upstream.client import HttpxUpstreamClient

pytestmark = pytest.mark.unit

_KEY = "test-service-key"

_OK: dict = {"id": "resp_1", "object": "response", "status": "completed", "output": []}


@pytest.fixture
async def captured(monkeypatch: pytest.MonkeyPatch, tmp_path) -> dict:
    seen: dict = {}

    async def create_response(self, payload: dict) -> dict:
        seen["payload"] = payload
        return _OK

    monkeypatch.setenv("ANONGW_MAPPING_DB_PATH", str(tmp_path / "mapping.db"))
    monkeypatch.setenv("ANONGW_SERVICE_API_KEY", _KEY)
    monkeypatch.setattr(HttpxUpstreamClient, "create_response", create_response)
    return seen


@pytest.fixture
async def tool_client(captured: dict) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(
        transport=ASGITransport(app=create_app()),
        base_url="http://test",
        headers={"Authorization": f"Bearer {_KEY}"},
    ) as http:
        yield http


_TOOLS = [
    {
        "type": "function",
        "name": "send_letter",
        "description": "Отправить письмо Ивану Петрову, тел. +7 916 253-47-81",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Адресат, например Анна Смирнова"},
                "copies": {"type": "integer", "description": "Число копий", "default": 1},
                "urgency": {"type": "string", "enum": ["срочно", "обычно"]},
            },
            "required": ["to"],
        },
    }
]


async def test_tool_descriptions_and_schema_texts_are_anonymized(
    tool_client: AsyncClient, captured: dict
) -> None:
    await tool_client.post(
        "/v1/responses",
        json={"model": "m", "input": "Отправь", "tools": _TOOLS},
    )

    sent = captured["payload"]["tools"][0]
    assert sent["name"] == "send_letter" and sent["strict"] is True
    assert sent["description"] == "Отправить письмо PERSON_1, тел. PHONE_1"
    # Структура схемы сохранена, типы и значения не-текстовых полей — прежние
    parameters = sent["parameters"]
    assert parameters["type"] == "object" and parameters["required"] == ["to"]
    assert parameters["properties"]["copies"] == {
        "type": "integer",
        "description": "Число копий",
        "default": 1,
    }
    assert parameters["properties"]["urgency"]["enum"] == ["срочно", "обычно"]
    assert parameters["properties"]["to"]["description"] == "Адресат, например PERSON_2"
    assert "Иван" not in json.dumps(sent, ensure_ascii=False)
    assert "Анна" not in json.dumps(sent, ensure_ascii=False)
    assert "+7 916 253-47-81" not in json.dumps(sent, ensure_ascii=False)


async def test_response_format_schema_texts_are_anonymized(
    tool_client: AsyncClient, captured: dict
) -> None:
    await tool_client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": "Составь письмо",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "letter",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "greeting": {
                                "type": "string",
                                "description": "Обращение к Ивану Петрову",
                            }
                        },
                    },
                },
                "verbosity": "low",
            },
        },
    )

    text = captured["payload"]["text"]
    assert text["verbosity"] == "low"
    schema = text["format"]["schema"]["properties"]["greeting"]
    assert schema == {"type": "string", "description": "Обращение к PERSON_1"}
    assert "Иван" not in json.dumps(captured["payload"], ensure_ascii=False)


async def test_marker_in_tool_description_resolves_the_context(
    tool_client: AsyncClient, captured: dict
) -> None:
    """Значения из описания функции участвуют в выводе контекста, как и сообщения."""
    await tool_client.post(
        "/v1/responses",
        json={"model": "m", "input": "Письмо от Ивана Петрова", "tools": _TOOLS},
    )
    await tool_client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": "Ещё раз",
            "tools": [_TOOLS[0] | {"description": "Для PERSON_1"}],
        },
    )

    second = captured["payload"]["tools"][0]["description"]
    assert second == "Для PERSON_1"  # маркер прошлого ответа узнаётся, новый не выдаётся
