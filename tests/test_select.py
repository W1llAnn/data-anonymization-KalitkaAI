"""Unit: логика сравнения участников (Р2 К2, span-метрики и цели ТЗ)."""

from __future__ import annotations

from pathlib import Path

import pytest
from eval.select import build_participants, leak_and_extra, meets_targets, span_prf

pytestmark = pytest.mark.unit


def test_leak_counts_entity_with_any_open_character() -> None:
    gold = [(0, 10, "PERSON"), (20, 35, "PHONE"), (40, 52, "ADDRESS")]
    # Персона найдена с другим типом (закрыта — не утечка), телефон — наполовину,
    # адрес не найден вовсе
    found = [(0, 10, "ADDRESS"), (20, 30, "PHONE")]

    assert leak_and_extra(gold, found) == (2, 0)


def test_extra_counts_characters_outside_annotation() -> None:
    gold = [(0, 10, "PERSON")]
    # Второй спан целиком лишний: 10 символов вне разметки
    found = [(0, 10, "PERSON"), (20, 30, "ADDRESS")]

    assert leak_and_extra(gold, [(-3, 10, "PERSON")]) == (0, 3)
    assert leak_and_extra(gold, found) == (0, 10)
    assert leak_and_extra(gold, list(gold)) == (0, 0)


def test_overlapping_covers_are_counted_once() -> None:
    from eval.select import _uncovered

    assert _uncovered(0, 20, [(0, 8), (5, 15), (14, 20)]) == 0
    assert _uncovered(0, 20, [(0, 8), (10, 15)]) == 7  # просвет 8–10 и хвост 15–20


def test_participants_without_model_and_natasha() -> None:
    """Без чекпойнта остаётся один участник — примечание объясняет почему."""
    participants, notes = build_participants(
        Path("models/absent"), 0.7, with_model=True, with_natasha=False
    )

    assert list(participants) == ["rules"]
    assert len(notes) == 1 and "недоступна" in notes[0]

    participants, notes = build_participants(
        Path("models/absent"), 0.7, with_model=False, with_natasha=False
    )

    assert list(participants) == ["rules"]
    assert notes == []


def test_journal_entry_names_model_only_for_model_participants() -> None:
    """Natasha и правила не работают с чекпойнтом — поле модели не должно его называть."""
    from eval.select import journal_entry

    result = {"metrics": {}, "leaks": 0, "overmasked_chars": 0}
    common = {
        "model": Path("models/pii-v2"),
        "threshold": 0.7,
        "dataset": "control_final",
        "size": 120,
        "recorded_at": "2026-12-13T00:00:00+00:00",
    }

    hybrid = journal_entry("hybrid(full)", result, **common)
    natasha = journal_entry("natasha", result, **common)

    assert hybrid["model"] == "models\\pii-v2" or hybrid["model"] == "models/pii-v2"
    assert hybrid["threshold"] == 0.7
    assert natasha["model"] == "natasha"
    assert "threshold" not in natasha
    assert meets_targets({}) is False  # пустых метрик нет — целей не выполняет


def test_span_prf_perfect() -> None:
    gold = [(0, 10, "PERSON"), (20, 35, "PHONE")]
    metrics = span_prf(gold, list(gold))

    assert metrics["PERSON"]["f1"] == 1.0
    assert metrics["PHONE"]["support"] == 1
    assert metrics["macro"]["f1"] == 1.0


def test_span_prf_counts_errors() -> None:
    gold = [(0, 10, "PERSON"), (20, 35, "PHONE")]
    found = [(0, 10, "PERSON"), (20, 30, "PHONE")]  # PHONE границы неверные

    metrics = span_prf(gold, found)

    assert metrics["PHONE"]["precision"] == 0.0  # найденный спан не совпал
    assert metrics["PHONE"]["recall"] == 0.0
    assert metrics["macro"]["f1"] < 1.0


def test_meets_targets_pass_and_fail() -> None:
    good = {
        "macro": {"precision": 0.95, "recall": 0.96, "f1": 0.95},
        "PERSON": {"precision": 1.0, "recall": 0.99, "f1": 1.0, "support": 10},
        "ADDRESS": {"precision": 0.9, "recall": 0.9, "f1": 0.9, "support": 5},
    }
    assert meets_targets(good)

    weak_address = {
        "macro": {"precision": 0.95, "recall": 0.96, "f1": 0.95},
        "PERSON": {"precision": 1.0, "recall": 0.99, "f1": 1.0, "support": 10},
        "ADDRESS": {"precision": 0.9, "recall": 0.85, "f1": 0.87, "support": 5},
    }
    assert not meets_targets(weak_address)  # recall по типу < 90%

    weak_overall = {
        "macro": {"precision": 0.89, "recall": 0.96, "f1": 0.92},
        "PERSON": {"precision": 0.89, "recall": 0.96, "f1": 0.92, "support": 10},
    }
    assert not meets_targets(weak_overall)  # precision macro < 90%


def test_render_table_explains_how_to_read_it() -> None:
    """Оговорки, без которых вывод из таблицы переворачивается."""
    from eval.select import render_table

    metrics = {
        "macro": {"precision": 1.0, "recall": 1.0, "f1": 1.0},
        "PERSON": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1},
    }
    results = {"rules": {"metrics": metrics, "leaks": 0, "overmasked_chars": 0}}

    def render(**kwargs: object) -> str:
        return "\n".join(
            render_table(
                results,
                dataset="d",
                source="control_final.jsonl",
                size=1,
                entities=1,
                notes=[],
                **kwargs,  # type: ignore[arg-type]
            )
        )

    text = render(names_from_pool=True, clean_texts=0)
    assert "## Как читать таблицу" in text
    assert "строгому спану" in text
    # контроль из пула словаря и без чистых текстов — обе оговорки на месте
    assert "которым построен словарь правил" in text
    assert "ложные срабатывания" in text
    # какая схема рекомендуемая, а какая — только умолчание в коде
    assert "рекомендуемая схема (`ANONGW_NER_SCOPE=full`" in text
    assert "значение по умолчанию в коде" in text

    # на выборке с широкими именами и чистыми текстами оговорок быть не должно
    text = render(names_from_pool=False, clean_texts=5)
    assert "которым построен словарь правил" not in text
    assert "ложные срабатывания" not in text
    assert "Ложные на чистых текстах" in text  # столбец есть в любой таблице


def test_render_table_on_clean_set_counts_only_false_finds() -> None:
    """Выборка без единой сущности: любая находка ложна, цели ТЗ — ноль находок."""
    from eval.select import render_table

    empty = {"macro": {"precision": 0.0, "recall": 0.0, "f1": 0.0}}
    results = {
        "rules": {"metrics": empty, "leaks": 0, "overmasked_chars": 0, "false_on_clean": 0},
        "model": {"metrics": empty, "leaks": 0, "overmasked_chars": 1081, "false_on_clean": 80},
    }
    lines = render_table(
        results,
        dataset="control_clean",
        source="control_clean.jsonl",
        size=120,
        entities=0,
        notes=[],
        clean_texts=120,
    )
    rows = [line for line in lines if line.startswith(("| rules ", "| model "))]

    assert rows[0].startswith("| rules | — | — | — | 0 | 0 | 0 | — | — | — | ✅ ПРОЙДЕНЫ |")
    assert rows[1].startswith("| model | — | — | — | 0 | 1081 | 80 | — | — | — | ❌ |")
    assert "любая находка ложна" in "\n".join(lines)


def test_journal_entry_on_clean_set() -> None:
    from eval.select import journal_entry

    common = {
        "model": Path("models/pii-v2"),
        "threshold": 0.7,
        "dataset": "control_clean",
        "size": 120,
        "recorded_at": "2026-12-13T00:00:00+00:00",
    }
    quiet = {
        "metrics": {},
        "leaks": 0,
        "overmasked_chars": 0,
        "false_on_clean": 0,
        "all_clean": True,
    }
    noisy = {
        "metrics": {},
        "leaks": 0,
        "overmasked_chars": 1081,
        "false_on_clean": 80,
        "all_clean": True,
    }

    assert journal_entry("rules", quiet, **common)["meets_targets"] is True
    noisy_entry = journal_entry("model", noisy, **common)
    assert noisy_entry["meets_targets"] is False
    assert noisy_entry["false_on_clean"] == 80


def test_render_summary_marks_sets_that_miss_targets() -> None:
    """Сводка «выборка × участник»: F1 и утечки; чистая выборка — число ложных находок."""
    from eval.select import render_document, render_summary

    perfect = {"macro": {"precision": 1.0, "recall": 1.0, "f1": 1.0}}
    weak = {
        "macro": {"precision": 0.6, "recall": 0.9, "f1": 0.7},
        "PERSON": {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 4},
    }
    empty = {"macro": {"precision": 0.0, "recall": 0.0, "f1": 0.0}}
    annotated = {
        "dataset": "control_a",
        "source": "control_a.jsonl",
        "size": 1,
        "entities": 2,
        "names_from_pool": False,
        "clean_texts": 0,
        "results": {
            "model": {"metrics": perfect, "leaks": 0, "overmasked_chars": 0},
            "rules": {"metrics": weak, "leaks": 4, "overmasked_chars": 0},
        },
    }
    clean = {
        "dataset": "control_b",
        "source": "control_b.jsonl",
        "size": 1,
        "entities": 0,
        "names_from_pool": False,
        "clean_texts": 1,
        "results": {
            "model": {
                "metrics": empty,
                "leaks": 0,
                "overmasked_chars": 0,
                "false_on_clean": 0,
                "all_clean": True,
            },
            "rules": {
                "metrics": empty,
                "leaks": 0,
                "overmasked_chars": 45,
                "false_on_clean": 3,
                "all_clean": True,
            },
        },
    }

    rows = render_summary([annotated, clean])

    assert rows[0] == "| Набор | Примеров | Сущностей | model | rules |"
    assert rows[2] == "| `control_a` | 1 | 2 | 1.000 (0) | 0.700 (4) ❌ |"
    assert rows[3] == "| `control_b` | 1 | 0 | 0 ложных | 3 ложных ❌ |"

    document = "\n".join(render_document([annotated, clean], []))

    # сводка, раздел на каждую выборку, метрики по типам и оговорки — по одному разу
    for heading in ("## Сводка", "## control_a", "## control_b", "## Как читать таблицы"):
        assert document.count(heading) == 1
    assert document.count("## Детали по типам") == 2
    assert "| model | — | — | — | 0 | 0 | 0 | — | — | — | ✅ ПРОЙДЕНЫ |" in document

    # одна выборка — прежний отчёт в одну таблицу
    single = "\n".join(render_document([annotated], []))
    assert single.startswith("# Выбор финальной модели (ТЗ п.1, п.8)")
    assert "## Сводка" not in single
