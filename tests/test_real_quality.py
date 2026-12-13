"""Unit: оценка на реальном документе — подсчёт попаданий и подписи (без torch)."""

from __future__ import annotations

from pathlib import Path

import pytest
from eval.real_quality import GOLD, build_finders, model_label, score

pytestmark = pytest.mark.unit


def test_model_label_names_the_model_not_checkpoint_folder() -> None:
    """Все чекпойнты лежат в каталоге best — подпись «best» не отличает модели."""
    assert model_label(Path("eval/checkpoints/c1-v3/best")) == "c1-v3"
    assert model_label(Path("models/rub-v1")) == "rub-v1"


def test_score_counts_exact_normalized_hits() -> None:
    found = [
        ("PERSON", "Сидоров  Михаил Иванович"),  # лишний пробел — то же значение
        ("PERSON", "Иванова Мария"),  # обрезанная фамилия — не совпадение
        ("ADDRESS", "г.Екатеринбург, ул. Гагарина, д. 14, кв. 49"),
    ]

    report, hit, gold, extra = score(found)

    assert gold == sum(len(values) for values in GOLD.values()) == 8
    assert hit == 2
    assert report["PERSON"] == {"gold": 2, "hit": 1, "found_total": 2}
    assert report["ADDRESS"]["hit"] == 1
    assert report["PHONE"] == {"gold": 0, "hit": 0, "found_total": 0}
    assert extra == [("PERSON", "Иванова Мария")]


def test_rules_mode_does_not_need_torch() -> None:
    finders, detail = build_finders(Path("models/absent"), 0.7, "rules")

    assert list(finders) == ["rules"]
    assert detail == "rules"
    assert [kind for kind, _ in finders["rules"]("Тел. +7 916 253-47-81")] == ["PHONE"]
