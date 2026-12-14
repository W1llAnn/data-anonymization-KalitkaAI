"""Гибрид «правила + модель» (финальный спринт, Р2 К1, ТЗ п.1)."""

from __future__ import annotations

import asyncio
import time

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


# --- Режим full (ANONGW_NER_SCOPE=full): модель первая по всем типам ---


def _span(text: str, entity_type: EntityType, value: str) -> Span:
    """Спан по подстроке текста — границы не считаются руками."""
    start = text.index(value)
    return Span(start, start + len(value), entity_type, value)


async def test_full_scope_accepts_all_model_types(tmp_path) -> None:
    text = "телефон модели модель@example.com"
    anonymizer = HybridAnonymizer(
        _store(tmp_path),
        FakeNer(
            [
                _span(text, EntityType.PHONE, "телефон модели"),
                _span(text, EntityType.EMAIL, "модель@example.com"),
            ]
        ),
        scope="full",
    )
    result = await anonymizer.anonymize(text, user_id="u1", context_id="c1")

    assert result.text == "PHONE_1 EMAIL_1"


async def test_full_scope_narrows_person_to_dictionary_name(tmp_path) -> None:
    """«Уважаемый Иван Петров» от модели → спан до имени: словарь правит границу."""
    text = "Уважаемый Иван Петров, документы готовы"
    anonymizer = HybridAnonymizer(
        _store(tmp_path),
        FakeNer([_span(text, EntityType.PERSON, "Уважаемый Иван Петров")]),
        scope="full",
    )
    result = await anonymizer.anonymize(text, user_id="u1", context_id="c1")

    assert result.text == "Уважаемый PERSON_1, документы готовы"
    assert [marker.original_value for marker in result.markers] == ["Иван Петров"]


async def test_full_scope_strips_salutation_for_name_outside_dictionary(tmp_path) -> None:
    """Имя вне словаря: слово-обращение снимается, остальное — как нашла модель."""
    text = "Уважаемый Гурам Патарая написал"
    anonymizer = HybridAnonymizer(
        _store(tmp_path),
        FakeNer([_span(text, EntityType.PERSON, "Уважаемый Гурам Патарая")]),
        scope="full",
    )
    result = await anonymizer.anonymize(text, user_id="u1", context_id="c1")

    assert result.text == "Уважаемый PERSON_1 написал"
    assert result.markers[0].original_value == "Гурам Патарая"


async def test_full_scope_rule_replaces_number_cut_short_by_model(tmp_path) -> None:
    """Модель обрезала номер — находка правила заменяет его, начало не остаётся открытым."""
    text = "паспорт 4510 123456"
    anonymizer = HybridAnonymizer(
        _store(tmp_path),
        FakeNer([_span(text, EntityType.DOC_ID, "510 123456")]),
        scope="full",
    )
    result = await anonymizer.anonymize(text, user_id="u1", context_id="c1")

    assert result.text == "паспорт DOC_ID_1"
    assert result.markers[0].original_value == "4510 123456"


async def test_full_scope_model_boundaries_win_over_covered_rule(tmp_path) -> None:
    """Правило целиком закрыто моделью — второй раз номер не маскируется."""
    text = "паспорт 4510 123456"
    anonymizer = HybridAnonymizer(
        _store(tmp_path),
        FakeNer([_span(text, EntityType.DOC_ID, "4510 123456")]),
        scope="full",
    )
    result = await anonymizer.anonymize(text, user_id="u1", context_id="c1")

    assert result.text == "паспорт DOC_ID_1"
    assert len(result.markers) == 1


async def test_full_scope_rule_type_wins_when_model_mislabels_number(tmp_path) -> None:
    """Модель подписала телефон документом — правило задаёт тип, и номер в другом
    написании получает тот же маркер, что и в прошлом упоминании."""
    first = "Тел. +7 916 253-47-81"
    second = "тот же номер 8 (916) 253-47-81?"
    store = _store(tmp_path)
    anonymizer = HybridAnonymizer(
        store,
        FakeNer([_span(second, EntityType.DOC_ID, "8 (916) 253-47-81")]),
        scope="full",
    )
    # первый ход: номер находит правило (модель промолчала)
    await anonymizer.anonymize(first, user_id="u1", context_id="c1")
    result = await anonymizer.anonymize(second, user_id="u1", context_id="c1")

    assert result.text == "тот же номер PHONE_1?"
    assert result.markers == ()  # новый маркер не создавался: номер уже известен
    stored = [marker.marker for marker in await store.list_context("u1", "c1")]
    assert stored == ["PHONE_1"]  # без второго маркера «документа» на тот же номер


async def test_full_scope_rules_cover_what_model_missed(tmp_path) -> None:
    anonymizer = HybridAnonymizer(_store(tmp_path), FakeNer([]), scope="full")
    result = await anonymizer.anonymize(
        "Тел. +7 916 253-47-81, г. Тверь, ул. Мира, д. 7", user_id="u1", context_id="c1"
    )

    assert result.text == "Тел. PHONE_1, ADDRESS_1"


async def test_inference_runs_off_the_event_loop(tmp_path) -> None:
    """Пока модель считает длинный текст, цикл событий свободен для других запросов."""
    text = "Гурам Патарая написал"

    class SlowNer:
        """Свёртка — синхронная и небыстрая, как у настоящей модели на длинном тексте."""

        def predict(self, value: str) -> list[Span]:
            time.sleep(0.4)
            return [_span(value, EntityType.PERSON, "Гурам Патарая")]

    anonymizer = HybridAnonymizer(_store(tmp_path), SlowNer(), scope="full")
    task = asyncio.create_task(anonymizer.anonymize(text, user_id="u1", context_id="c1"))
    ticks = 0
    while not task.done():
        await asyncio.sleep(0.02)
        ticks += 1
    result = await task

    assert result.text == "PERSON_1 написал"
    assert ticks >= 10  # 0,4 с свёртки — не меньше 15 тактов по 20 мс: цикл не стоял


async def test_default_scope_unchanged_by_full_mode(tmp_path) -> None:
    """Без scope границы персоны — как нашла модель, PHONE/EMAIL от неё не принимаются."""
    text = "Уважаемый Гурам Патарая написал"
    anonymizer = HybridAnonymizer(
        _store(tmp_path),
        FakeNer([_span(text, EntityType.PERSON, "Уважаемый Гурам Патарая")]),
    )
    result = await anonymizer.anonymize(text, user_id="u1", context_id="c1")

    assert result.text == "PERSON_1 написал"
    assert result.markers[0].original_value == "Уважаемый Гурам Патарая"
