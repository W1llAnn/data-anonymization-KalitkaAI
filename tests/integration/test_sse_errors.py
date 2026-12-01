"""Ошибки модели в SSE-потоке (неделя 5, пуш 1, Р1) — реестр №9."""

from __future__ import annotations

import json

import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.integration


def _events(raw: str) -> list[tuple[str, dict]]:
    parsed: list[tuple[str, dict]] = []
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        name = ""
        data: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event: "):
                name = line[len("event: ") :]
            elif line.startswith("data: "):
                data.append(line[len("data: ") :])
        parsed.append((name, json.loads("".join(data))))
    return parsed


async def test_009_upstream_failure_completes_stream_with_failed_event(
    service_client: AsyncClient,
) -> None:
    """Отказ модели в стриме — соединение не обрывается: приходит response.failed."""
    response = await service_client.post(
        "/v1/responses", json={"model": "mock-fail", "input": "текст", "stream": True}
    )

    # Статус 200: поток начался, ошибка передана событием, а не обрывом
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = _events(response.text)
    names = [name for name, _ in events]
    assert names == ["response.failed"]  # других событий не было

    failed = events[0][1]["response"]
    assert failed["status"] == "failed"
    assert failed["model"] == "mock-fail"
    assert failed["error"]["type"] == "upstream_error"
    assert failed["id"].startswith("resp_")


async def test_normal_stream_not_affected_by_error_handling(service_client: AsyncClient) -> None:
    response = await service_client.post(
        "/v1/responses", json={"model": "mock-echo", "input": "текст", "stream": True}
    )
    events = _events(response.text)
    assert events[0][0] == "response.created"
    assert events[-1][0] == "response.completed"
    assert not any(name == "response.failed" for name, _ in events)


async def test_non_stream_failure_still_returns_502(service_client: AsyncClient) -> None:
    """Вне стрима ошибка модели остаётся 502 — поведение не изменилось."""
    response = await service_client.post(
        "/v1/responses", json={"model": "mock-fail", "input": "текст"}
    )
    assert response.status_code == 502
    assert response.json()["error"]["type"] == "upstream_error"
