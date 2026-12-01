"""Гибрид «правила + модель» (финальный спринт, Р2 К1, ТЗ п.1)."""

from __future__ import annotations

import pytest

from anongw.anonymizer.hybrid import HybridAnonymizer
from anongw.contracts import EntityType, Span
from anongw.mapping.sqlite_store import SqliteMappingStore

pytestmark = pytest.mark.unit


class FakeNer:
    """Фальшевый предиктор: отдаёт фиксированные спаны независимо от текста."""

    def __init__(self, spans: list[Span]) -> None:
        self._spans = spans

    def predict(self, text: str) -> list[Span]:
        return self._spans


def _store(tmp_path) -> SqliteMappingStore:
    return SqliteMappingStore(str(tmp_path / "m.db"))


async def test_model_finds_person_rules_miss(tmp_path) -> None:
    """Имя вне словаря правил находит модель — гибрид берёт лучшее из двух."""
    anonymizer = HybridAnonymizer(
        _store(tmp_path),
        FakeNer([Span(0, 13, EntityType.PERSON, "Гурам Патарая")]),
    )
    result = await anonymizer.anonymize(
        "Гурам Патарая оставил тел. +7 916 253-47-81", user_id="u1", context_id="c1"
    )

    assert "PERSON_1" in result.text
    assert "PHONE_1" in result.text
    assert result.text.index("PERSON_1") < result.text.index("PHONE_1")


async def test_rules_priority_over_model_overlap(tmp_path) -> None:
    """Пересечение с находкой правила → спан модели отбрасывается (приоритет §3)."""
    # Канонический адрес правила найдут сами; модель «нашла» более широкий спан
    anonymizer = HybridAnonymizer(
        _store(tmp_path),
        FakeNer([Span(10, 45, EntityType.ADDRESS, "Тверь, ул. Мира, д. 7 и ещё что-то")]),
    )
    result = await anonymizer.anonymize(
        "Адрес: г. Тверь, ул. Мира, д. 7, офис 3", user_id="u1", context_id="c1"
    )

    assert "ADDRESS_1" in result.text
    # Модельный дубль не породил второй маркер
    assert result.text.count("ADDRESS") == 1


async def test_model_phone_and_email_types_ignored(tmp_path) -> None:
    """Модель отвечает только за PERSON/ADDRESS — PHONE/EMAIL от неё не принимаются."""
    anonymizer = HybridAnonymizer(
        _store(tmp_path),
        FakeNer(
            [
                Span(0, 15, EntityType.PHONE, "телефон модели"),
                Span(16, 35, EntityType.EMAIL, "модель@example.com"),
            ]
        ),
    )
    result = await anonymizer.anonymize(
        "телефон модели модель@example.com", user_id="u1", context_id="c1"
    )

    assert "PHONE_" not in result.text
    assert "EMAIL_" not in result.text


async def test_model_overlaps_resolved_to_longer(tmp_path) -> None:
    """Два пересекающихся спана модели → остаётся более длинный."""
    anonymizer = HybridAnonymizer(
        _store(tmp_path),
        FakeNer(
            [
                Span(0, 5, EntityType.PERSON, "Гурам"),
                Span(0, 13, EntityType.PERSON, "Гурам Патарая"),
            ]
        ),
    )
    result = await anonymizer.anonymize("Гурам Патарая написал", user_id="u1", context_id="c1")

    assert result.text == "PERSON_1 написал"


async def test_hybrid_consistent_numbering_across_requests(tmp_path) -> None:
    """Маркеры гибрида живут в том же хранилище: сквозная нумерация сохраняется."""
    store = _store(tmp_path)
    anonymizer = HybridAnonymizer(store, FakeNer([Span(0, 13, EntityType.PERSON, "Гурам Патарая")]))

    first = await anonymizer.anonymize(
        "Гурам Патарая, +7 916 253-47-81", user_id="u1", context_id="c1"
    )
    second = await anonymizer.anonymize("Гурам Патарая снова", user_id="u1", context_id="c1")

    assert first.text == "PERSON_1, PHONE_1"
    assert second.text == "PERSON_1 снова"
