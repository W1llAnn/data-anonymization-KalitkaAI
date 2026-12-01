"""Потоковое восстановление маркеров (финальный спринт, Р5 К1, ТЗ п.7)."""

from __future__ import annotations

import pytest

from anongw.api.pipeline import restore_json
from anongw.contracts import EntityType, Marker
from anongw.mapping.sqlite_store import SqliteMappingStore
from anongw.restorer.stream import StreamingRestorer

pytestmark = pytest.mark.unit


async def _restorer(tmp_path, max_buffer: int = 1024) -> StreamingRestorer:
    store = SqliteMappingStore(str(tmp_path / "m.db"))
    await store.put(
        "u1", "c1", Marker("PERSON_1", EntityType.PERSON, "Ивану Петрову", "иван петров")
    )
    return StreamingRestorer(store, user_id="u1", context_id="c1", max_buffer=max_buffer)


async def test_marker_split_between_feeds(tmp_path) -> None:
    restorer = await _restorer(tmp_path)

    first = await restorer.feed("Задача для PER")
    second = await restorer.feed("SON_1 готова")
    tail = await restorer.flush()

    # «PER» удержан в буфере, целиком маркер восстановлен
    assert first == "Задача для "
    assert second == "Ивану Петрову готова"
    assert tail == ""


async def test_complete_marker_held_until_flush(tmp_path) -> None:
    """Полный маркер держится в буфере: следующая delta может продолжить номер."""
    restorer = await _restorer(tmp_path)

    emitted = await restorer.feed("PERSON_1")
    assert emitted == ""  # ещё не отдали: номер может продолжиться

    tail = await restorer.flush()
    assert tail == "Ивану Петрову"


async def test_unknown_marker_number_passthrough(tmp_path) -> None:
    restorer = await _restorer(tmp_path)

    await restorer.feed("PERSON_1")
    await restorer.feed("2")  # PERSON_12 в таблице нет
    tail = await restorer.flush()

    assert tail == "PERSON_12"  # неизвестные маркеры не восстанавливаются


async def test_buffer_overflow_flushes(tmp_path) -> None:
    restorer = await _restorer(tmp_path, max_buffer=10)

    emitted = await restorer.feed("очень длинный текст без ПДн целиком")

    assert "очень длинный текст" in emitted  # аварийный сброс отдал буфер
    assert await restorer.flush() == ""


async def test_plain_text_passes_through(tmp_path) -> None:
    restorer = await _restorer(tmp_path)

    emitted = await restorer.feed("Обычный текст без маркеров, 12345, дата 12.10.2026. ")

    assert emitted == "Обычный текст без маркеров, 12345, дата 12.10.2026. "


async def test_restore_json_structure(tmp_path) -> None:
    store = SqliteMappingStore(str(tmp_path / "m.db"))
    await store.put(
        "u1", "c1", Marker("PERSON_1", EntityType.PERSON, "Ивану Петрову", "иван петров")
    )

    async def restore(text: str) -> str:
        from anongw.restorer.service import MappingRestorer

        return await MappingRestorer(store).restore(text, user_id="u1", context_id="c1")

    restored = await restore_json(
        '{"title": "Позвонить PERSON_1", "priority": 1, "tags": ["PERSON_1"]}',
        restore,
    )

    import json

    data = json.loads(restored)
    assert data == {"title": "Позвонить Ивану Петрову", "priority": 1, "tags": ["Ивану Петрову"]}
