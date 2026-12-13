"""Клиент внешней модели."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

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

    async def create_response(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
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
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                async with client.stream(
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
