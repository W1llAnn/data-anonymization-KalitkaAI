"""Unit: оценка на реальном документе — подсчёт попаданий и подписи (без torch).

Эталон в тестах синтетический: реальные значения в репозиторий не входят, скрипт читает
их из локального файла (T-024).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval.real_quality import Gold, build_finders, load_gold, model_label, score

pytestmark = pytest.mark.unit

GOLD: Gold = {
    "PERSON": ["Кузнецов Артём Павлович", "Петрова Анна Олеговна"],
    "ADDRESS": ["г. Тверь, ул. Боровая, д. 4", "г. Тула, пр-т Мира, д. 10"],
    "DOC_ID": ["4501 № 123456"],
    "PHONE": [],
}


def test_model_label_names_the_model_not_checkpoint_folder() -> None:
    """Все чекпойнты лежат в каталоге best — подпись «best» не отличает модели."""
    assert model_label(Path("eval/checkpoints/c1-v3/best")) == "c1-v3"
    assert model_label(Path("models/pii-v2")) == "pii-v2"


def test_score_counts_exact_normalized_hits() -> None:
    found = [
        ("PERSON", "Кузнецов  Артём Павлович"),  # лишний пробел — то же значение
        ("PERSON", "Петрова Анна"),  # обрезанная фамилия — не совпадение
        ("ADDRESS", GOLD["ADDRESS"][0]),
    ]

    report, hit, total, extra = score(found, GOLD)

    assert total == 5  # 2 персоны, 2 адреса, 1 документ
    assert hit == 2
    assert report["PERSON"] == {"gold": 2, "hit": 1, "found_total": 2}
    assert report["ADDRESS"]["hit"] == 1
    assert report["PHONE"] == {"gold": 0, "hit": 0, "found_total": 0}
    assert extra == [("PERSON", "Петрова Анна")]


def test_load_gold_reads_local_json(tmp_path: Path) -> None:
    path = tmp_path / "gold.json"
    path.write_text(json.dumps({"PERSON": ["Иванов Иван"]}, ensure_ascii=False), encoding="utf-8")
    assert load_gold(path) == {"PERSON": ["Иванов Иван"]}


def test_load_gold_requires_local_file(tmp_path: Path) -> None:
    """Эталон с реальными значениями в репозиторий не входит — без файла оценка не начинается."""
    with pytest.raises(SystemExit, match="реальные исходные"):
        load_gold(tmp_path / "absent.json")


def test_rules_mode_does_not_need_torch() -> None:
    finders, detail = build_finders(Path("models/absent"), 0.7, "rules")

    assert list(finders) == ["rules"]
    assert detail == "rules"
    assert [kind for kind, _ in finders["rules"]("Тел. +7 916 253-47-81")] == ["PHONE"]
