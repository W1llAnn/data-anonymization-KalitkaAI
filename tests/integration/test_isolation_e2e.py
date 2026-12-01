"""Изоляция пользователей e2e и TTL-аудит (финальный спринт, Р5 К2, ТЗ п.3/п.9).

Ключевой сценарий изоляции: ОДИНАКОВЫЙ маркер у двух пользователей указывает
на РАЗНЫЕ исходные значения — восстановление не пересекает контексты.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from anongw.app import create_app

pytestmark = pytest.mark.integration

SERVICE_KEY = "test-service-key"


@pytest.fixture
async def isolated_service(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mock_llm_url: str
) -> AsyncIterator[tuple[AsyncClient, object]]:
    """Сервис + доступ к его состоянию (для ручной dated-экспирации записей)."""
    monkeypatch.setenv("ANONGW_MAPPING_DB_PATH", str(tmp_path / "mapping.db"))
    monkeypatch.setenv("ANONGW_MODEL_BASE_URL", mock_llm_url)
    monkeypatch.setenv("ANONGW_SERVICE_API_KEY", SERVICE_KEY)
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": f"Bearer {SERVICE_KEY}"},
    ) as http:
        yield http, app


def _answer(response_json: dict) -> str:
    return response_json["output"][0]["content"][0]["text"]


async def test_036_same_marker_different_users_different_values(
    isolated_service: tuple[AsyncClient, object],
) -> None:
    client, _ = isolated_service
    restore = {"x-anongw-restore": "true"}

    # У каждого пользователя свой телефон → один и тот же маркер PHONE_1
    first = await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "Тел. +7 111 111-11-11"},
        headers={"x-anongw-user": "u1"},
    )
    second = await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "Тел. +7 222 222-22-22"},
        headers={"x-anongw-user": "u2"},
    )
    assert _answer(first.json()) == "Тел. PHONE_1"
    assert _answer(second.json()) == "Тел. PHONE_1"

    # Восстановление: PHONE_1 разворачивается в ЗНАЧЕНИЕ СВОЕГО пользователя
    restored_first = await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "PHONE_1"},
        headers={**restore, "x-anongw-user": "u1"},
    )
    restored_second = await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "PHONE_1"},
        headers={**restore, "x-anongw-user": "u2"},
    )

    assert _answer(restored_first.json()) == "+7 111 111-11-11"
    assert _answer(restored_second.json()) == "+7 222 222-22-22"


async def test_036_numbering_independent_across_conversations(
    isolated_service: tuple[AsyncClient, object],
) -> None:
    client, _ = isolated_service

    for user in ("alice", "bob"):
        await client.post(
            "/v1/responses",
            json={"model": "mock-echo", "input": "Тел. +7 900 111-11-11"},
            headers={"x-anongw-user": user},
        )

    alice_second = await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "Новый +7 900 222-22-22 и снова +7 900 111-11-11"},
        headers={"x-anongw-user": "alice"},
    )
    bob_second = await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "Новый +7 900 333-33-33"},
        headers={"x-anongw-user": "bob"},
    )

    # У alice в её контексте: старый PHONE_1, новый PHONE_2
    assert _answer(alice_second.json()).count("PHONE_1") == 1
    assert "PHONE_2" in _answer(alice_second.json())
    # У bob его PHONE_1 — это его собственный номер, нумерация независима
    assert _answer(bob_second.json()) == "Новый PHONE_1"


async def test_036_users_isolated_in_stream_mode_b(
    isolated_service: tuple[AsyncClient, object],
) -> None:
    client, _ = isolated_service

    await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "Тел. +7 111 111-11-11"},
        headers={"x-anongw-user": "u1"},
    )
    await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "Тел. +7 222 222-22-22"},
        headers={"x-anongw-user": "u2"},
    )

    first = await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "PHONE_1", "stream": True},
        headers={"x-anongw-restore": "true", "x-anongw-user": "u1"},
    )
    second = await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "PHONE_1", "stream": True},
        headers={"x-anongw-restore": "true", "x-anongw-user": "u2"},
    )

    assert "+7 111 111-11-11" in first.text
    assert "+7 222 222-22-22" in second.text


async def test_037_expired_ttl_marker_unknown_e2e(
    isolated_service: tuple[AsyncClient, object],
) -> None:
    client, app = isolated_service
    store = app.state.mapping_store

    await client.post(
        "/v1/responses", json={"model": "mock-echo", "input": "Тел. +7 111 111-11-11"}
    )

    # Аудит TTL: вручную устареваем записи (часы ждать нельзя — TTL целочисленный)
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    with store._lock:
        store._conn.execute("UPDATE mappings SET expires_at = ?", (past,))
        store._conn.commit()

    # Просроченный маркер неизвестен: не восстанавливается, передаётся как есть
    restored = await client.post(
        "/v1/responses",
        json={"model": "mock-echo", "input": "PHONE_1"},
        headers={"x-anongw-restore": "true"},
    )
    assert _answer(restored.json()) == "PHONE_1"

    # Фоновая чистка удалит его при следующем проходе
    assert await store.cleanup_expired() == 1
