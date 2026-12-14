"""Подстановка в потоке (режим Б) на событиях формата Responses API (ТЗ п.3, п.7).

Сервис проверяется на потоке, где маркер разрезан между delta (заглушка
mock-echo-3 режет текст по 3 символа): дельты, итоговый текст и завершённый
объект должны совпадать, исходные значения — не уходить модели.
"""

from __future__ import annotations

import json

import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.integration

_TOOLS = [{"type": "function", "name": "create_task", "parameters": {"type": "object"}}]


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_parts: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_parts.append(line[len("data: ") :])
        events.append((event_name, json.loads("".join(data_parts))))
    return events


def _only(events: list[tuple[str, dict]], name: str) -> dict:
    matching = [data for event, data in events if event == name]
    assert len(matching) == 1, f"ожидается одно событие {name}, получено {len(matching)}"
    return matching[0]


async def _recorded_payload(mock_llm_url: str) -> dict:
    async with AsyncClient() as http:
        recorded = (await http.get(f"{mock_llm_url}/__recorded")).json()
    return recorded[-1]["payload"]


async def test_stream_restore_deltas_done_and_completed_agree(
    service_client: AsyncClient, mock_llm_url: str
) -> None:
    restored = "Тел. +7 916 253-47-81"
    await service_client.post(
        "/v1/responses", json={"model": "mock-echo", "input": f"Перезвоните: {restored}"}
    )

    response = await service_client.post(
        "/v1/responses",
        json={"model": "mock-echo-3", "input": "Тел. PHONE_1", "stream": True},
        headers={"x-anongw-restore": "true"},
    )
    events = _parse_sse(response.text)

    deltas = "".join(data["delta"] for name, data in events if name == "response.output_text.delta")
    assert deltas == restored
    assert _only(events, "response.output_text.done")["text"] == restored
    part = _only(events, "response.content_part.done")["part"]["text"]
    item = _only(events, "response.output_item.done")["item"]["content"][0]["text"]
    final = events[-1][1]["response"]
    assert part == item == final["output"][0]["content"][0]["text"] == restored
    # Имена событий не подменены синтетической delta, маркеров клиенту не осталось
    assert events[-1][0] == "response.completed"
    assert "PHONE_1" not in response.text

    payload = await _recorded_payload(mock_llm_url)
    assert "+7 916 253-47-81" not in str(payload)
    assert "PHONE_1" in str(payload)


async def test_stream_restore_function_call_arguments(
    service_client: AsyncClient, mock_llm_url: str
) -> None:
    await service_client.post(
        "/v1/responses", json={"model": "mock-echo", "input": "Позвонить Ивану Петрову"}
    )

    response = await service_client.post(
        "/v1/responses",
        json={"model": "mock-fc", "tools": _TOOLS, "input": "Позвонить PERSON_1", "stream": True},
        headers={"x-anongw-restore": "true"},
    )
    events = _parse_sse(response.text)

    arguments = '{"title": "Позвонить Ивану Петрову", "priority": 1}'
    deltas = "".join(
        data["delta"] for name, data in events if name == "response.function_call_arguments.delta"
    )
    assert deltas == arguments
    assert _only(events, "response.function_call_arguments.done")["arguments"] == arguments
    assert _only(events, "response.output_item.done")["item"]["arguments"] == arguments
    call = events[-1][1]["response"]["output"][0]
    assert call["arguments"] == arguments
    assert call["id"] == "fc_1" and call["call_id"] == "call_1" and call["name"] == "create_task"
    assert "PERSON_1" not in response.text
    assert json.loads(call["arguments"]) == {"title": "Позвонить Ивану Петрову", "priority": 1}

    payload = await _recorded_payload(mock_llm_url)
    assert "Иван" not in str(payload)


async def test_stream_mode_a_keeps_markers_in_every_event(service_client: AsyncClient) -> None:
    """Без режима Б (по умолчанию) маркеры проходят насквозь во всех событиях."""
    response = await service_client.post(
        "/v1/responses", json={"model": "mock-echo-3", "input": "Тел. PHONE_1", "stream": True}
    )
    events = _parse_sse(response.text)

    deltas = "".join(data["delta"] for name, data in events if name == "response.output_text.delta")
    assert deltas == "Тел. PHONE_1"
    assert _only(events, "response.output_text.done")["text"] == "Тел. PHONE_1"
    assert events[-1][1]["response"]["output"][0]["content"][0]["text"] == "Тел. PHONE_1"


async def test_stream_restore_unknown_marker_stays(service_client: AsyncClient) -> None:
    """Маркера нет в таблице соответствий — он остаётся как есть (ТЗ: неизвестные не трогаем)."""
    response = await service_client.post(
        "/v1/responses",
        json={"model": "mock-echo-3", "input": "Персона PERSON_7 пишет", "stream": True},
        headers={"x-anongw-restore": "true"},
    )
    events = _parse_sse(response.text)

    deltas = "".join(data["delta"] for name, data in events if name == "response.output_text.delta")
    assert deltas == "Персона PERSON_7 пишет"
    assert _only(events, "response.output_text.done")["text"] == "Персона PERSON_7 пишет"
