"""Хранилище соответствий в памяти: тесты, оценка и запуск без файла на диске."""

from __future__ import annotations

import re

from anongw.contracts import Marker

_MARKER_RE = re.compile(r"^(?P<kind>[A-Z_]+)_(?P<number>[1-9][0-9]*)$")


class InMemoryMappingStore:
    """Тот же набор методов, что у SQLite-хранилища (`MarkerNumberingStore`), но без
    диска, TTL и фоновой чистки. Срок жизни записей — срок жизни процесса.
    """

    def __init__(self) -> None:
        self._data: dict[tuple[str, str, str], Marker] = {}

    async def get(self, user_id: str, context_id: str, marker: str) -> Marker | None:
        return self._data.get((user_id, context_id, marker))

    async def put(self, user_id: str, context_id: str, marker: Marker) -> None:
        await self.put_many(user_id, context_id, [marker])

    async def put_many(self, user_id: str, context_id: str, markers: list[Marker]) -> None:
        for marker in markers:
            self._data[(user_id, context_id, marker.marker)] = marker

    async def get_by_values(
        self, user_id: str, context_id: str, normalized_values: list[str]
    ) -> dict[str, Marker]:
        found: dict[str, Marker] = {}
        for stored in await self.list_context(user_id, context_id):
            if stored.normalized_value in normalized_values:
                found[str(stored.normalized_value)] = stored
        return found

    async def list_context(self, user_id: str, context_id: str) -> list[Marker]:
        return [
            stored
            for (user, context, _), stored in self._data.items()
            if user == user_id and context == context_id
        ]

    async def max_marker_numbers(
        self, user_id: str, context_id: str, entity_types: list[str]
    ) -> dict[str, int]:
        highest: dict[str, int] = {}
        for stored in await self.list_context(user_id, context_id):
            match = _MARKER_RE.match(stored.marker)
            if match and match["kind"] in entity_types:
                number = int(match["number"])
                highest[match["kind"]] = max(number, highest.get(match["kind"], 0))
        return highest

    async def cleanup_expired(self) -> int:
        return 0
