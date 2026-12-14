"""SQLite-хранилище соответствий (неделя 1, пуш 5, Р5).

Схема — schema.sql, применяется при инициализации. Изоляция по паре
(user_id, context_id), TTL через expires_at (просроченная запись равна
отсутствующей). Синхронный sqlite3 внутри async-методов: операции точечные,
отдельный асинхронный драйвер не заводим (docs/architecture.md §6).
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

from anongw.contracts import EntityType, Marker

_SCHEMA = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")

_COLUMNS = (
    "user_id, context_id, marker, entity_type, original_value, "
    "normalized_value, created_at, expires_at"
)
_INSERT = f"INSERT OR REPLACE INTO mappings ({_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
# У sqlite3 есть предел числа переменных в одном запросе (32766, в старых сборках
# 999): списки в IN (…) идут порциями
_CHUNK = 900


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _chunks(values: list) -> Iterator[list]:
    for start in range(0, len(values), _CHUNK):
        yield values[start : start + _CHUNK]


def _highest_number(markers: Iterable[tuple[str, str]]) -> dict[str, int]:
    """Максимальный номер маркера по типу: (marker, entity_type) → старт нумерации."""
    highest: dict[str, int] = {}
    for marker, entity_type in markers:
        suffix = marker.rsplit("_", 1)[-1]
        if suffix.isdigit():
            highest[entity_type] = max(highest.get(entity_type, 0), int(suffix))
    return highest


class SqliteMappingStore:
    """Реализация контракта MappingStore поверх SQLite."""

    def __init__(self, db_path: str, ttl_hours: int = 24) -> None:
        self._ttl = timedelta(hours=ttl_hours)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    @staticmethod
    def _marker_of(row: sqlite3.Row) -> Marker:
        return Marker(
            marker=row["marker"],
            entity_type=EntityType(row["entity_type"]),
            original_value=row["original_value"],
            normalized_value=row["normalized_value"],
        )

    async def get(self, user_id: str, context_id: str, marker: str) -> Marker | None:
        query = f"SELECT {_COLUMNS} FROM mappings WHERE user_id = ? AND context_id = ? AND marker = ? AND expires_at > ?"  # noqa: E501
        with self._lock:
            row = self._conn.execute(
                query, (user_id, context_id, marker, _utcnow().isoformat())
            ).fetchone()
        return self._marker_of(row) if row is not None else None

    async def put(self, user_id: str, context_id: str, marker: Marker) -> None:
        await self.put_many(user_id, context_id, [marker])

    async def get_by_value(
        self, user_id: str, context_id: str, normalized_value: str
    ) -> Marker | None:
        """Маркер по нормализованному значению — для повторных упоминаний (Р2)."""
        return (await self.get_by_values(user_id, context_id, [normalized_value])).get(
            normalized_value
        )

    async def get_by_values(
        self, user_id: str, context_id: str, normalized_values: list[str]
    ) -> dict[str, Marker]:
        """Маркеры по списку значений одним проходом: значение → маркер."""
        found: dict[str, Marker] = {}
        with self._lock:
            now = _utcnow().isoformat()
            for chunk in _chunks(list(dict.fromkeys(normalized_values))):
                placeholders = ",".join("?" for _ in chunk)
                query = (
                    f"SELECT {_COLUMNS} FROM mappings "
                    "WHERE user_id = ? AND context_id = ? "
                    f"AND normalized_value IN ({placeholders}) AND expires_at > ?"
                )
                rows = self._conn.execute(query, [user_id, context_id, *chunk, now]).fetchall()
                for row in rows:
                    found[row["normalized_value"]] = self._marker_of(row)
        return found

    async def list_context(self, user_id: str, context_id: str) -> list[Marker]:
        """Все живые маркеры контекста — для консистентности частичных повторов."""
        query = (
            f"SELECT {_COLUMNS} FROM mappings "
            "WHERE user_id = ? AND context_id = ? AND expires_at > ?"
        )
        with self._lock:
            rows = self._conn.execute(
                query, (user_id, context_id, _utcnow().isoformat())
            ).fetchall()
        return [self._marker_of(row) for row in rows]

    async def find_contexts_by_values(
        self, user_id: str, normalized_values: list[str]
    ) -> dict[str, int]:
        """Контексты-кандидаты по нормализованным значениям: context_id → число совпадений.

        Вход для алгоритма вывода context_id из истории (docs/mapping/context-id.md).
        """
        if not normalized_values:
            return {}
        hits: dict[str, int] = {}
        with self._lock:
            now = _utcnow().isoformat()
            for chunk in _chunks(list(dict.fromkeys(normalized_values))):
                placeholders = ",".join("?" for _ in chunk)
                query = (
                    "SELECT context_id, COUNT(DISTINCT normalized_value) AS hits "
                    "FROM mappings "
                    f"WHERE user_id = ? AND normalized_value IN ({placeholders}) "
                    "AND expires_at > ? "
                    "GROUP BY context_id"
                )
                rows = self._conn.execute(query, [user_id, *chunk, now]).fetchall()
                for row in rows:
                    hits[row["context_id"]] = hits.get(row["context_id"], 0) + int(row["hits"])
        return hits

    async def find_contexts_by_markers(
        self, user_id: str, markers: list[str]
    ) -> list[tuple[str, int]]:
        """Контексты по маркерам из истории клиента (restore-режим, ТЗ п.6)."""
        if not markers:
            return []
        hits: dict[str, int] = {}
        with self._lock:
            now = _utcnow().isoformat()
            for chunk in _chunks(list(dict.fromkeys(markers))):
                placeholders = ",".join("?" for _ in chunk)
                query = (
                    "SELECT context_id, COUNT(DISTINCT marker) AS hits "
                    "FROM mappings "
                    f"WHERE user_id = ? AND marker IN ({placeholders}) AND expires_at > ? "
                    "GROUP BY context_id"
                )
                rows = self._conn.execute(query, [user_id, *chunk, now]).fetchall()
                for row in rows:
                    hits[row["context_id"]] = hits.get(row["context_id"], 0) + int(row["hits"])
        return list(hits.items())

    async def latest_created_at(self, user_id: str, context_id: str) -> str | None:
        """Последняя активность контекста — тай-брейк resolve_context."""
        with self._lock:
            row = self._conn.execute(
                "SELECT MAX(created_at) AS ts FROM mappings WHERE user_id = ? AND context_id = ?",
                (user_id, context_id),
            ).fetchone()
        return row["ts"] if row is not None else None

    async def max_marker_numbers(
        self, user_id: str, context_id: str, entity_types: list[str]
    ) -> dict[str, int]:
        """Максимальный номер маркера по каждому типу — старт сквозной нумерации."""
        if not entity_types:
            return {}
        placeholders = ",".join("?" for _ in entity_types)
        with self._lock:
            rows = self._conn.execute(
                "SELECT marker, entity_type FROM mappings "
                f"WHERE user_id = ? AND context_id = ? AND entity_type IN ({placeholders})",
                [user_id, context_id, *entity_types],
            ).fetchall()
        return _highest_number((row["marker"], row["entity_type"]) for row in rows)

    async def next_marker_number(self, user_id: str, context_id: str, entity_type: str) -> int:
        """Следующий свободный номер маркера типа в контексте (сквозная нумерация)."""
        highest = await self.max_marker_numbers(user_id, context_id, [entity_type])
        return highest.get(entity_type, 0) + 1

    async def put_many(self, user_id: str, context_id: str, markers: list[Marker]) -> None:
        """Пакетная запись: одна транзакция на все маркеры запроса."""
        if not markers:
            return
        now = _utcnow()
        created_at, expires_at = now.isoformat(), (now + self._ttl).isoformat()
        rows = [
            (
                user_id,
                context_id,
                marker.marker,
                str(marker.entity_type),
                marker.original_value,
                marker.normalized_value,
                created_at,
                expires_at,
            )
            for marker in markers
        ]
        with self._lock:
            self._conn.executemany(_INSERT, rows)
            self._conn.commit()

    async def cleanup_expired(self) -> int:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM mappings WHERE expires_at <= ?", (_utcnow().isoformat(),)
            )
            self._conn.commit()
            return cursor.rowcount

    def close(self) -> None:
        self._conn.close()
