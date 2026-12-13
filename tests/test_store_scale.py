"""Хранилище и анонимизатор на тексте с числом значений выше предела sqlite3 (T-013).

Предел переменных в одном запросе — 32766; текст из 40 000 телефонов раньше
давал «too many SQL variables» и 500.
"""

from __future__ import annotations

import time

import pytest

from anongw.anonymizer.persistent import PersistentAnonymizer
from anongw.mapping.context import resolve_context
from anongw.mapping.sqlite_store import SqliteMappingStore

pytestmark = pytest.mark.unit

_COUNT = 40_000


def _phones(count: int) -> list[tuple[str, str]]:
    """Различные телефоны: (текст «+7 9xx xxx-xx-xx», нормализованное значение)."""
    phones = []
    for index in range(count):
        digits = f"9{index:09d}"  # 10 цифр после +7
        phones.append((f"+7 {digits[:3]} {digits[3:6]}-{digits[6:8]}-{digits[8:]}", f"7{digits}"))
    return phones


async def test_anonymize_more_values_than_sqlite_variable_limit(tmp_path) -> None:
    text = ", ".join(phone for phone, _ in _phones(_COUNT))
    store = SqliteMappingStore(str(tmp_path / "m.db"))
    anonymizer = PersistentAnonymizer(store)

    started = time.perf_counter()
    first = await anonymizer.anonymize(text, user_id="u1", context_id="c1")
    elapsed = time.perf_counter() - started

    assert first.text.count("PHONE_") == _COUNT
    assert "+7" not in first.text
    assert len(first.markers) == _COUNT
    assert first.text.startswith("PHONE_1, PHONE_2, PHONE_3, PHONE_4")
    assert elapsed < 30, f"40 000 значений маскировались {elapsed:.1f} с"

    # Повторный запрос: все значения известны, новых маркеров нет, текст тот же
    second = await anonymizer.anonymize(text, user_id="u1", context_id="c1")
    assert second.text == first.text
    assert second.markers == ()


async def test_context_resolution_above_variable_limit(tmp_path) -> None:
    phones = _phones(_COUNT)
    store = SqliteMappingStore(str(tmp_path / "m.db"))
    await PersistentAnonymizer(store).anonymize(
        ", ".join(phone for phone, _ in phones), user_id="u1", context_id="c1"
    )

    resolved = await resolve_context(store, "u1", [normalized for _, normalized in phones])

    assert resolved == "c1"
    assert await resolve_context(store, "u1", ["нет такого значения"]) != "c1"


async def test_batch_writes_keep_numbering_and_repeats(tmp_path) -> None:
    """Пакетная запись не ломает сквозную нумерацию и повторы в одном тексте."""
    store = SqliteMappingStore(str(tmp_path / "m.db"))
    anonymizer = PersistentAnonymizer(store)

    first = await anonymizer.anonymize(
        "Тел. +7 916 253-47-81 и ещё раз +7 916 253-47-81, Иван Петров, ivan@example.com",
        user_id="u1",
        context_id="c1",
    )
    second = await anonymizer.anonymize(
        "Анна Смирнова, +7 916 253-47-81, ivan@example.com, a@ex.com",
        user_id="u1",
        context_id="c1",
    )

    assert first.text == ("Тел. PHONE_1 и ещё раз PHONE_1, PERSON_1, EMAIL_1")
    assert [marker.marker for marker in first.markers] == ["PHONE_1", "PERSON_1", "EMAIL_1"]
    assert second.text == "PERSON_2, PHONE_1, EMAIL_1, EMAIL_2"
    assert [marker.marker for marker in second.markers] == ["PERSON_2", "EMAIL_2"]
