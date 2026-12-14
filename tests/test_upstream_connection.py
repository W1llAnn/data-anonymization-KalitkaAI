"""Клиент внешней модели живёт столько же, сколько сервис (T-037)."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from anongw.config import Settings
from anongw.upstream import client as client_module
from anongw.upstream.client import HttpxUpstreamClient

pytestmark = pytest.mark.unit

_OK = {"id": "resp_1", "object": "response", "status": "completed", "output": []}


class _Handler:
    """Ответ внешней модели: обычный объект, а по флагу — поток событий."""

    def __init__(self) -> None:
        self.sse = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.sse:
            return httpx.Response(
                200,
                text="event: done\ndata: {}\n\n",
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json=_OK, headers={"content-type": "application/json"})


def _upstream(monkeypatch: pytest.MonkeyPatch, created: list[httpx.AsyncClient]) -> _Handler:
    """Клиент сервиса с подставным транспортом; созданные клиенты попадают в created."""
    real_client = httpx.AsyncClient
    handler = _Handler()

    def factory(**kwargs: object) -> httpx.AsyncClient:
        client = real_client(transport=httpx.MockTransport(handler), **kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(client_module.httpx, "AsyncClient", factory)
    return handler


async def test_one_client_serves_all_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Создание клиента — это загрузка сертификатов и настройка пула соединений: на каждый
    запрос оно стоило полсекунды на машине с Windows, а с настоящей моделью — ещё и
    TLS-рукопожатие."""
    created: list[httpx.AsyncClient] = []
    handler = _upstream(monkeypatch, created)
    upstream = HttpxUpstreamClient(Settings(model_base_url="http://upstream"))

    for _ in range(3):
        assert await upstream.create_response({"model": "m", "input": "текст"}) == _OK
    handler.sse = True
    lines = [line async for line in upstream.stream_response({"model": "m", "input": "текст"})]

    assert lines[:2] == ["event: done", "data: {}"]
    assert len(created) == 1


async def test_client_is_recreated_after_close(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[httpx.AsyncClient] = []
    _upstream(monkeypatch, created)
    upstream = HttpxUpstreamClient(Settings(model_base_url="http://upstream"))
    await upstream.create_response({"model": "m", "input": "текст"})

    await upstream.aclose()
    await upstream.aclose()  # повторное закрытие — не ошибка
    await upstream.create_response({"model": "m", "input": "текст"})

    assert len(created) == 2
    assert created[0].is_closed


@pytest.mark.parametrize(
    ("base_url", "trust_env"),
    [
        ("http://127.0.0.1:9000", False),
        ("http://localhost:9000", False),
        ("https://api.example.com/v1", True),
    ],
)
async def test_loopback_upstream_never_uses_a_proxy(
    monkeypatch: pytest.MonkeyPatch, base_url: str, trust_env: bool
) -> None:
    """Локальная заглушка — напрямую: httpx берёт системный прокси Windows из реестра, не читая
    список обхода, и запросы к 127.0.0.1 уходили через прокси (T-067)."""
    created: list[httpx.AsyncClient] = []
    _upstream(monkeypatch, created)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")  # закрытый порт: прокси «не работает»

    await HttpxUpstreamClient(Settings(model_base_url=base_url)).create_response(
        {"model": "m", "input": "текст"}
    )

    assert created[0]._trust_env is trust_env


async def test_shutdown_closes_the_upstream_client() -> None:
    from anongw.app import _lifespan
    from anongw.mapping.store import InMemoryMappingStore

    closed: list[bool] = []

    async def aclose() -> None:
        closed.append(True)

    state = SimpleNamespace(
        ner_model=None,
        mapping_store=InMemoryMappingStore(),
        settings=SimpleNamespace(cleanup_interval_seconds=3600),
        upstream=SimpleNamespace(aclose=aclose),
    )

    async with _lifespan(SimpleNamespace(state=state)):  # type: ignore[arg-type]
        assert closed == []

    assert closed == [True]
