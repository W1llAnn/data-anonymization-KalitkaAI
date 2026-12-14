"""Сохранность чисел, структуры и связей при замене (ТЗ п.8) — на правилах, без torch."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from eval.preservation import check_example, load_examples, run_scheme, summarize

from anongw.anonymizer.persistent import PersistentAnonymizer
from anongw.mapping.store import InMemoryMappingStore
from anongw.restorer.service import MappingRestorer

pytestmark = pytest.mark.unit

TRAIN = Path("dataset/train")


def entity(cut: tuple[int, int], entity_id: str, value: str = "Иванову") -> dict:
    return {
        "start": cut[0],
        "end": cut[1],
        "entity_id": entity_id,
        "entity_type": "PERSON",
        "text": value,
    }


def cut_of(source: str, word: str, occurrence: int = 0) -> tuple[int, int]:
    start = source.index(word) if not occurrence else source.index(word, source.index(word) + 1)
    return start, start + len(word)


def test_perfect_replacement_has_no_losses() -> None:
    source = "Заказ № 123 от 05.03.2026: Иванову передать в 14:00."
    cut = cut_of(source, "Иванову")
    prepared = source.replace("Иванову", "PERSON_1")

    check = check_example(source, [entity(cut, "e1")], [cut], prepared, source)

    assert check.lost is False
    assert (check.numbers_kept, check.numbers_total) == (3, 3)  # номер, дата, время


def test_useful_number_replaced_by_false_find_is_lost() -> None:
    """Ложная находка на номере заказа: замена точечная, но полезное число потеряно."""
    source = "Заказ № 1234567890 принят."
    cut = cut_of(source, "1234567890")

    check = check_example(source, [], [cut], source.replace("1234567890", "DOC_ID_1"), source)

    assert check.structure_ok is True
    assert (check.numbers_kept, check.numbers_total) == (0, 1)
    assert check.lost is True


def test_structure_broken_when_text_between_markers_changes() -> None:
    source = "Позвоните Иванову завтра."
    cut = cut_of(source, "Иванову")

    check = check_example(source, [entity(cut, "e1")], [cut], "Позвоните PERSON_1, завтра.", source)

    assert check.structure_ok is False
    assert check.lost is True


def test_links_follow_repeated_mentions() -> None:
    """Один объект в двух упоминаниях: один маркер — связь цела, два — потеряна."""
    source = "Иванову передать. Иванову позвонить."
    cuts = [cut_of(source, "Иванову"), cut_of(source, "Иванову", occurrence=1)]
    entities = [entity(cuts[0], "e1"), entity(cuts[1], "e1")]

    linked = check_example(source, entities, cuts, "PERSON_1 передать. PERSON_1 позвонить.", source)
    broken = check_example(source, entities, cuts, "PERSON_1 передать. PERSON_2 позвонить.", source)

    assert (linked.links_kept, linked.links_total, linked.lost) == (1, 1, False)
    assert (broken.links_kept, broken.links_total, broken.lost) == (0, 1, True)


def test_missed_mention_is_not_a_link_loss() -> None:
    """Пропуск — вопрос полноты поиска: у не найденного упоминания связи не рвутся."""
    source = "Иванову передать. Иванову позвонить."
    second = cut_of(source, "Иванову", occurrence=1)
    entities = [entity(cut_of(source, "Иванову"), "e1"), entity(second, "e1")]

    check = check_example(
        source, entities, [second], "Иванову передать. PERSON_1 позвонить.", source
    )

    assert check.structure_ok is True
    assert (check.links_kept, check.links_total) == (1, 1)
    assert check.lost is False


def test_two_objects_with_one_marker_break_distinction() -> None:
    source = "Иванову передать. Петрову позвонить."
    cuts = [cut_of(source, "Иванову"), cut_of(source, "Петрову")]
    entities = [entity(cuts[0], "e1"), entity(cuts[1], "e2", "Петрову")]
    restored = "Иванову передать. Иванову позвонить."

    check = check_example(
        source, entities, cuts, "PERSON_1 передать. PERSON_1 позвонить.", restored
    )

    assert check.distinct_ok is False
    assert check.restored_exact is False
    assert "Иванову позвонить" in check.restore_difference


def test_summarize_reports_shares() -> None:
    total = summarize([check_example("а", [], [], "а", "а")] * 3)
    assert total["examples"] == 3
    assert total["numbers_share"] == 1.0
    assert total["structure_share"] == 1.0
    assert summarize([])["restore_share"] == 1.0


def run_rules(name: str) -> dict[str, float]:
    store = InMemoryMappingStore()
    checks = asyncio.run(
        run_scheme(PersistentAnonymizer(store), MappingRestorer(store), load_examples(TRAIN / name))
    )
    return summarize(checks)


@pytest.mark.parametrize(
    "name",
    ["control_clean.jsonl", "control_exam_clean.jsonl", "control_exam2_clean.jsonl"],
)
def test_rules_keep_clean_texts_untouched(name: str) -> None:
    """ТЗ: тексты без персональных данных правила не трогают — дословно."""
    total = run_rules(name)
    assert total["examples"] == 120
    assert total["numbers_share"] == 1.0
    assert total["structure_ok"] == 120
    assert total["restored_exact"] == 120


@pytest.mark.parametrize(
    "name", ["control_final.jsonl", "control_variety.jsonl", "control_exam2.jsonl"]
)
def test_rules_keep_everything_outside_values(name: str) -> None:
    """Числа вне значений, текст между маркерами, связи и обратная подстановка — без потерь."""
    total = run_rules(name)
    assert total["examples"] == 120
    assert total["numbers_share"] == 1.0
    assert total["structure_ok"] == 120
    assert total["links_kept"] == total["links_total"]
    assert total["distinct_ok"] == 120
    assert total["restored_exact"] == 120


def test_linked_mentions_restore_with_first_writing() -> None:
    """Один человек записан по-разному: маркер один, подстановка возвращает запись первого
    упоминания — значения на месте, но текст уже не дословно."""
    source = "Уважаемый Младан Каратыгин! М. Каратыгину сообщаем."
    full, short = cut_of(source, "Младан Каратыгин"), cut_of(source, "М. Каратыгину")
    entities = [entity(full, "e1"), entity(short, "e1")]
    prepared = source.replace("Младан Каратыгин", "PERSON_1").replace("М. Каратыгину", "PERSON_1")

    linked = check_example(
        source,
        entities,
        [full, short],
        prepared,
        source.replace("М. Каратыгину", "Младан Каратыгин"),
    )

    assert linked.restore_ok is True
    assert linked.restored_exact is False
    assert (linked.links_kept, linked.links_total) == (1, 1)
    assert linked.lost is False  # «дословно» — не потеря: это цена одного маркера

    # а вот чужое значение вместо своего — потеря
    wrong = check_example(
        source, entities, [full, short], prepared, source.replace("Младан Каратыгин", "Иван Петров")
    )
    assert wrong.restore_ok is False
    assert wrong.lost is True

    total = summarize([linked, wrong])
    assert (total["restore_ok"], total["restored_verbatim"]) == (1, 0)
    assert total["restore_share"] == 0.5
