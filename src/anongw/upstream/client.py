"""Клиент внешней модели."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlsplit

import httpx

from anongw.config import Settings
from anongw.contracts import UpstreamError


class HttpxUpstreamClient:
    """Обращается к API внешней модели; ключ модели отделён от ключа сервиса (ТЗ п.7).

    Ошибки сети и статусов оборачиваются в UpstreamError для единообразной
    обработки в API-слое.
    """

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.model_base_url.rstrip("/")
        self._api_key = settings.model_api_key
        self._timeout = httpx.Timeout(120.0)
        self._client: httpx.AsyncClient | None = None

    def _connection(self) -> httpx.AsyncClient:
        """Один клиент на всё время работы сервиса.

        Создание клиента — это загрузка корневых сертификатов и настройка пула
        соединений (полсекунды на машине с Windows), а новое соединение с настоящей
        моделью — ещё и TLS-рукопожатие. На каждом запросе то и другое не нужно.
        """
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=self._timeout, trust_env=not _is_loopback(self._base_url)
            )
        return self._client

    async def aclose(self) -> None:
        """Закрывается при выключении сервиса — вместе с соединениями с моделью."""
        if self._client is not None:
            client, self._client = self._client, None
            await client.aclose()

    async def create_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._connection().post(
                f"{self._base_url}/v1/responses",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise UpstreamError(f"Ошибка внешней модели: {exc}") from exc
        return _response_object(response)

    async def stream_response(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        """Стриминг SSE-событий от внешней модели построчно.

        Ошибки до первого события превращаются в UpstreamError; ошибка в середине
        потока — тоже UpstreamError: маршрут завершает поток событием response.failed.
        """
        try:
            async with self._connection().stream(
                "POST",
                f"{self._base_url}/v1/responses",
                json=payload,
                headers={"Authorization": f"Bearer {self._api_key}"},
            ) as response:
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                if not content_type.startswith("text/event-stream"):
                    # статус 200, а потока нет: JSON с ошибкой, HTML страницы входа…
                    raise UpstreamError(
                        "Ошибка внешней модели: вместо потока SSE получен ответ "
                        f"типа {content_type or 'без указания типа'}"
                    )
                async for line in response.aiter_lines():
                    yield line
        except httpx.HTTPError as exc:
            raise UpstreamError(f"Ошибка внешней модели: {exc}") from exc


def _is_loopback(base_url: str) -> bool:
    """Локальная заглушка модели — всегда напрямую.

    httpx берёт системный прокси Windows из реестра, не читая список обхода: запросы
    к 127.0.0.1 уходили через прокси и рвались, когда прокси-приложение не работало.
    """
    return urlsplit(base_url).hostname in {"localhost", "127.0.0.1", "::1"}


def _response_object(response: httpx.Response) -> dict[str, Any]:
    """Тело ответа — объект Responses API. Всё остальное (не JSON, JSON без output,
    массив) — ошибка внешней модели: клиент получит 502, а не 500 сервиса."""
    try:
        data = response.json()
    except ValueError as exc:
        raise UpstreamError("Ошибка внешней модели: ответ не является JSON") from exc
    if not isinstance(data, dict) or not isinstance(data.get("output"), list):
        raise UpstreamError("Ошибка внешней модели: в ответе нет объекта response с output")
    return data
