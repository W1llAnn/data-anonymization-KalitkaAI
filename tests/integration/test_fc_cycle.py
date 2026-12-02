"""Function calling end-to-end (финальный спринт, Р4 К1, ТЗ п.6, реестр №19, 21–22)."""

from __future__ import annotations

import json

import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.integration


_TOOLS = [{"type": "function", "name": "create_task", "parameters": {"type": "object"}}]


def _find_fc(response_json: dict) -> dict:
    return next(item for item in response_json["output"] if item["type"] == "function_call")


async def test_019_model_function_call_forwarded_with_ids(
    service_client: AsyncClient, mock_llm_url: str
) -> None:
    async with AsyncClient() as http:
        await http.delete(f"{mock_llm_url}/__recorded")

    body = {
        "model": "mock-fc",
        "tools": _TOOLS,
        "input": "Создай задачу для Ивану Петрову, тел. +7 916 253-47-81",
    }
    response = await service_client.post("/v1/responses", json=body)
    assert response.status_code == 200

    fc = _find_fc(response.json())
    # id/call_id/name сохранены, аргументы модели — с маркером, без исходных ПДн
    assert fc["id"] == "fc_1"
    assert fc["call_id"] == "call_1"
    assert fc["name"] == "create_task"
    assert "PERSON_1" in fc["arguments"]
    assert "+7 916 253-47-81" not in fc["arguments"]

    async with AsyncClient() as http:
        recorded = (await http.get(f"{mock_llm_url}/__recorded")).json()
    sent = str(recorded[0]["payload"])
    assert "+7 916 253-47-81" not in sent
    assert "PERSON_1" in sent


async def test_function_call_output_anonymized_and_cycle_closes(
    service_client: AsyncClient, mock_llm_url: str
) -> None:
    async with AsyncClient() as http:
        await http.delete(f"{mock_llm_url}/__recorded")

    # Второй ход цикла: клиент вернул результат функции с ПДн внутри
    body = {
        "model": "mock-fc",
        "tools": _TOOLS,
        "input": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "create_task",
                "arguments": '{"title": "Звонок"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "Задача создана, исполнитель Иван Петров, тел. +7 916 253-47-81",
            },
        ],
    }
    response = await service_client.post("/v1/responses", json=body)
    assert response.status_code == 200

    # Модель получила замкнутый цикл и ответила финальным сообщением
    answer = response.json()["output"][0]["content"][0]["text"]
    assert answer == "CYCLE_DONE"

    # fc-элементы ушли к модели анонимизированными: ПДн из output нет,
    # id/call_id сохранены, JSON-структура arguments цела
    async with AsyncClient() as http:
        recorded = (await http.get(f"{mock_llm_url}/__recorded")).json()
    items = recorded[0]["payload"]["input"]
    by_type = {item["type"]: item for item in items}

    assert "Иван Петров" not in str(items)
    assert "+7 916 253-47-81" not in str(items)
    assert by_type["function_call"]["id"] == "fc_1"
    assert by_type["function_call_output"]["call_id"] == "call_1"
    assert json.loads(by_type["function_call"]["arguments"]) == {"title": "Звонок"}


async def test_fc_items_anonymized_in_history(
    service_client: AsyncClient, mock_llm_url: str
) -> None:
    """fc-элемент в истории: arguments анонимизируются, id/call_id сохраняются."""
    async with AsyncClient() as http:
        await http.delete(f"{mock_llm_url}/__recorded")

    body = {
        "model": "mock-echo",
        "input": [
            {
                "type": "function_call",
                "id": "fc_9",
                "call_id": "call_9",
                "name": "note",
                "arguments": '{"text": "тел. +7 900 111-11-11"}',
            },
        ],
    }
    await service_client.post("/v1/responses", json=body, headers={"x-anongw-user": "u1"})
    await service_client.post("/v1/responses", json=body, headers={"x-anongw-user": "u2"})

    async with AsyncClient() as http:
        recorded = (await http.get(f"{mock_llm_url}/__recorded")).json()
    assert len(recorded) == 2

    for entry in recorded:
        item = entry["payload"]["input"][0]
        assert item["type"] == "function_call"
        assert item["id"] == "fc_9" and item["call_id"] == "call_9"
        assert json.loads(item["arguments"]) == {"text": "тел. PHONE_1"}
    assert "+7 900 111-11-11" not in str(recorded)
