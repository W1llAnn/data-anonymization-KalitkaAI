"""Внешняя модель отвечает не объектом Responses API → 502, а не 500 (T-015)."""

from __future__ import annotations

import json

import httpx
import pytest

from anongw.config import Settings
from anongw.contracts import UpstreamError
from anongw.upstream import client as client_module
from anongw.upstream.client import HttpxUpstreamClient

pytestmark = pytest.mark.unit


def _upstream(monkeypatch: pytest.MonkeyPatch, handler) -> HttpxUpstreamClient:
    """Клиент с подставным транспортом: ответ внешней модели задаёт handler."""
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        client_module.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    return HttpxUpstreamClient(Settings(model_base_url="http://upstream"))


@pytest.mark.parametrize(
    ("body", "content_type"),
    [
        ("<html>Bad Gateway</html>", "text/html"),
        ("not json at all", "text/plain"),
        ("[1, 2, 3]", "application/json"),
        ('{"error": {"message": "quota exceeded"}}', "application/json"),
        ("", "application/json"),
    ],
)
async def test_garbage_response_is_upstream_error(
    monkeypatch: pytest.MonkeyPatch, body: str, content_type: str
) -> None:
    upstream = _upstream(
        monkeypatch,
        lambda request: httpx.Response(200, text=body, headers={"content-type": content_type}),
    )

    with pytest.raises(UpstreamError, match="Ошибка внешней модели"):
        await upstream.create_response({"model": "m", "input": "текст"})


async def test_valid_response_object_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"id": "resp_1", "object": "response", "status": "completed", "output": []}
    upstream = _upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200, json=payload, headers={"content-type": "application/json"}
        ),
    )

    assert await upstream.create_response({"model": "m", "input": "текст"}) == payload


async def test_stream_that_is_not_sse_is_upstream_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Статус 200 и JSON вместо потока — ошибка модели: маршрут завершит поток response.failed."""
    body = json.dumps({"error": {"message": "rate limited"}})
    upstream = _upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200, text=body, headers={"content-type": "application/json"}
        ),
    )

    with pytest.raises(UpstreamError, match="вместо потока SSE"):
        _ = [line async for line in upstream.stream_response({"model": "m", "input": "текст"})]


async def test_stream_without_content_type_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    upstream = _upstream(monkeypatch, lambda request: httpx.Response(200, text="data: {}"))

    with pytest.raises(UpstreamError, match="вместо потока SSE"):
        _ = [line async for line in upstream.stream_response({"model": "m", "input": "текст"})]


async def test_sse_stream_passes_through(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            text='event: response.created\ndata: {"type": "response.created"}\n\n',
            headers={"content-type": "text/event-stream; charset=utf-8"},
        )

    upstream = _upstream(monkeypatch, handler)

    lines = [line async for line in upstream.stream_response({"model": "m", "input": "текст"})]

    assert lines == ["event: response.created", 'data: {"type": "response.created"}', ""]
