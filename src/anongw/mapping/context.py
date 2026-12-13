"""Вывод context_id из нормализованных значений истории (docs/mapping/context-id.md).

Алгоритм: контекст-кандидаты ищутся по значениям; побеждает контекст с максимумом
совпадений, при равенстве — самый свежий по created_at. Нет кандидатов — новый uuid.
"""

from __future__ import annotations

import uuid
from typing import Protocol

from anongw.contracts import Marker


class ContextResolverStore(Protocol):
    """Часть хранилища, нужная для вывода контекста."""

    async def find_contexts_by_values(
        self, user_id: str, normalized_values: list[str]
    ) -> dict[str, int]: ...

    async def find_contexts_by_markers(
        self, user_id: str, markers: list[str]
    ) -> list[tuple[str, int]]: ...

    async def latest_created_at(self, user_id: str, context_id: str) -> str | None: ...


class MarkerNumberingStore(Protocol):
    """Часть хранилища, нужная анонимизатору: пакетные чтение и запись, чтобы
    текст с десятками тысяч значений не превращался в отдельный запрос и
    транзакцию на каждое."""

    async def get_by_values(
        self, user_id: str, context_id: str, normalized_values: list[str]
    ) -> dict[str, Marker]: ...

    async def list_context(self, user_id: str, context_id: str) -> list[Marker]: ...

    async def max_marker_numbers(
        self, user_id: str, context_id: str, entity_types: list[str]
    ) -> dict[str, int]: ...

    async def put_many(self, user_id: str, context_id: str, markers: list[Marker]) -> None: ...


async def resolve_context(
    store: ContextResolverStore,
    user_id: str,
    normalized_values: list[str],
    markers: list[str] | None = None,
) -> str:
    """Контекст по сигналам истории: значения ПДн и маркеры из прошлого ответа.

    Маркеры — равноправный сигнал: клиент в restore-режиме шлёт историю с
    маркерами (ТЗ п.6), и они указывают на тот же контекст, что и значения.
    """
    candidates = await store.find_contexts_by_values(user_id, normalized_values)
    if markers:
        for context_id, hits in await store.find_contexts_by_markers(user_id, markers):
            candidates[context_id] = candidates.get(context_id, 0) + hits
    if not candidates:
        return uuid.uuid4().hex

    best_hits = max(candidates.values())
    finalists = [cid for cid, hits in candidates.items() if hits == best_hits]
    if len(finalists) == 1:
        return finalists[0]

    latest: str | None = None
    winner = finalists[0]
    for context_id in finalists:
        created_at = await store.latest_created_at(user_id, context_id)
        if created_at is not None and (latest is None or created_at > latest):
            latest, winner = created_at, context_id
    return winner
