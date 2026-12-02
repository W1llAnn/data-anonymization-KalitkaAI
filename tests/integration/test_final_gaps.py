"""Закрытие остатка реестра: №8 (отмена клиента), №17, №18 (финальный спринт, Р6)."""

from __future__ import annotations

import httpx
import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.integration


def _answer(response_json: dict) -> str:
    return response_json["output"][0]["content"][0]["text"]


async def test_008_client_cancel_completes_without_hang(service_client: AsyncClient) -> None:
    """Клиент обрывает SSE-поток на середине: сервер не зависает и готов к новым запросам.

    httpx закрывает соединение после первой delta; корректность = сервис отвечает
    на следующий запрос быстро (отмена распространилась, релей завершён).
    """
    transport = service_client._transport  # тот же ASGI-транспорт, отдельный поток чтения
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as raw:
        async with raw.stream(
            "POST",
            "/v1/responses",
            json={
                "model": "mock-echo",
                "input": "Длинный текст про PERSON_1 и ещё много слов",
                "stream": True,
            },
            headers={"Authorization": "Bearer test-service-key"},
        ) as response:
            chunks: list[bytes] = []
            async for chunk in response.aiter_bytes():
                chunks.append(chunk)
                break  # клиент «отваливается» после первого куска

        # Соединение закрыто клиентом — сервер должен освободиться
        health = await service_client.get("/health")
        assert health.status_code == 200

        # И повторный полный запрос работает (нет «залипшего» релея)
        followup = await service_client.post(
            "/v1/responses", json={"model": "mock-echo", "input": "текст"}
        )
        assert followup.status_code in (200, 502)
    assert chunks, "поток не начал отвечать"


async def test_017_two_persons_one_request_distinct_markers(
    service_client: AsyncClient,
) -> None:
    response = await service_client.post(
        "/v1/responses",
        json={
            "model": "mock-echo",
            "input": "Письмо от Ивану Петрову передали Анну Смирнову",
        },
    )
    answer = _answer(response.json())
    assert "PERSON_1" in answer and "PERSON_2" in answer
    assert answer != answer.replace("PERSON", "")


async def test_017_same_person_different_cases_one_marker(
    service_client: AsyncClient,
) -> None:
    response = await service_client.post(
        "/v1/responses",
        json={
            "model": "mock-echo",
            "input": "Письмо для Ивану Петрову подписал Иван Петров",
        },
    )
    answer = _answer(response.json())
    assert answer.count("PERSON_1") == 2


async def test_018_new_context_restarts_numbering(service_client: AsyncClient) -> None:
    first = await service_client.post(
        "/v1/responses", json={"model": "mock-echo", "input": "Тел. +7 111 111-11-11"}
    )
    assert "PHONE_1" in _answer(first.json())

    # Диалог без сигналов (ни ПДн, ни маркеров) → новый контекст
    await service_client.post("/v1/responses", json={"model": "mock-echo", "input": "Привет!"})

    fresh = await service_client.post(
        "/v1/responses", json={"model": "mock-echo", "input": "Тел. +7 222 222-22-22"}
    )
    # Нумерация нового контекста начинается с начала
    assert _answer(fresh.json()) == "Тел. PHONE_1"
