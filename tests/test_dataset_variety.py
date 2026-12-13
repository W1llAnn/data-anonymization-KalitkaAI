"""Данные v5: шаблоны разнообразия и шесть контролей (аудит по ТЗ 13.12.2026).

train_v5 = train_v4 без изменений + 3220 примеров разнообразия по 23 шаблонам (сид 507).
Контроли, в обучении их нет:
- виденные — control_variety (сид 508), control_clean (сид 509): на них разбирались ошибки
  первой модели, поэтому они служат для отбора;
- первый экзамен — control_exam (сид 510), control_exam_clean (сид 511): одна оценка
  четырёх кандидатов, после чего набор считается разобранным;
- второй экзамен — control_exam2 (сид 512), control_exam2_clean (сид 513): одно
  подтверждение финалиста.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import pytest
from dataset.generator import __main__ as generator
from dataset.generator.holdouts import (
    DEV_CLEAN_BUILDERS,
    DEV_VARIETY_BUILDERS,
    EXAM2_BUILDERS,
    EXAM2_CLEAN_BUILDERS,
    EXAM_BUILDERS,
    EXAM_CLEAN_BUILDERS,
)
from dataset.generator.validate import validate_file
from dataset.generator.variety import VARIETY_BUILDERS, build_variety_example
from docx import Document

from anongw.anonymizer.rules import detect

pytestmark = pytest.mark.unit

TRAIN = Path("dataset/train")
VARIETY_COUNT = 3220
PER_TEMPLATE = VARIETY_COUNT // len(VARIETY_BUILDERS)
TRAIN_V4_COUNT = 4500
CONTROLS = [  # сплит, сид, файл, строители
    ("control_variety", 508, "control_variety.jsonl", DEV_VARIETY_BUILDERS),
    ("control_clean", 509, "control_clean.jsonl", DEV_CLEAN_BUILDERS),
    ("control_exam", 510, "control_exam.jsonl", EXAM_BUILDERS),
    ("control_exam_clean", 511, "control_exam_clean.jsonl", EXAM_CLEAN_BUILDERS),
    ("control_exam2", 512, "control_exam2.jsonl", EXAM2_BUILDERS),
    ("control_exam2_clean", 513, "control_exam2_clean.jsonl", EXAM2_CLEAN_BUILDERS),
]
CLEAN_PREFIXES = ("clean_", "control_clean_", "exam_clean_", "exam2_clean_")


def rows(name: str) -> list[dict]:
    return [json.loads(line) for line in (TRAIN / name).read_text(encoding="utf-8").splitlines()]


def run_generator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *arguments: str) -> Path:
    out = tmp_path / "out.jsonl"
    monkeypatch.setattr(
        "sys.argv",
        [
            "dataset.generator",
            "--out",
            str(out),
            "--registry",
            str(tmp_path / "registry.csv"),
            *arguments,
        ],
    )
    generator.main()
    return out


def test_variety_examples_are_deterministic() -> None:
    first = [build_variety_example(random.Random(507), index) for index in range(46)]
    second = [build_variety_example(random.Random(507), index) for index in range(46)]
    assert first == second
    # полный круг шаблонов — в малых выборках все представлены
    assert {example.template for example in first} == {
        builder.__name__.removeprefix("build_") for builder in VARIETY_BUILDERS
    }


def test_train_v5_regenerates_from_one_command(tmp_path: Path, monkeypatch) -> None:
    out = run_generator(
        tmp_path, monkeypatch, "--split", "train_v5", "--count", str(VARIETY_COUNT), "--seed", "507"
    )
    assert out.read_bytes() == (TRAIN / "train_v5.jsonl").read_bytes()


def test_train_v5_starts_with_train_v4() -> None:
    v4 = (TRAIN / "train_v4.jsonl").read_bytes()
    assert (TRAIN / "train_v5.jsonl").read_bytes().startswith(v4)
    assert len(rows("train_v5.jsonl")) == TRAIN_V4_COUNT + VARIETY_COUNT


@pytest.mark.parametrize(("split", "seed", "name", "_"), CONTROLS)
def test_control_regenerates(
    tmp_path: Path, monkeypatch, split: str, seed: int, name: str, _
) -> None:
    out = run_generator(
        tmp_path, monkeypatch, "--split", split, "--count", "120", "--seed", str(seed)
    )
    assert out.read_bytes() == (TRAIN / name).read_bytes()


@pytest.mark.parametrize(
    "name", ["train_v5.jsonl", "control_wide.jsonl", *[control[2] for control in CONTROLS]]
)
def test_markup_is_valid(name: str) -> None:
    assert validate_file(TRAIN / name) == []


def test_control_templates_are_not_trained() -> None:
    trained = {row["template"] for row in rows("train_v5.jsonl")}
    for _, _, name, builders in CONTROLS:
        control = {row["template"] for row in rows(name)}
        assert control == {builder.__name__.removeprefix("build_") for builder in builders}
        assert control & trained == set()


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "control_variety.jsonl",
            {"PERSON": 200, "PHONE": 120, "EMAIL": 120, "ADDRESS": 120, "DOC_ID": 80},
        ),
        (
            "control_exam.jsonl",
            {"PERSON": 280, "PHONE": 120, "EMAIL": 80, "ADDRESS": 80, "DOC_ID": 80},
        ),
        (
            "control_exam2.jsonl",
            {"PERSON": 240, "PHONE": 120, "EMAIL": 80, "ADDRESS": 80, "DOC_ID": 80},
        ),
        (
            "control_wide.jsonl",
            {"PERSON": 120, "PHONE": 80, "EMAIL": 120, "ADDRESS": 80, "DOC_ID": 120},
        ),
    ],
)
def test_annotated_controls_meet_size_requirements(name: str, expected: dict[str, int]) -> None:
    """ТЗ: контроль ≥ 100 примеров и ≥ 50 сущностей каждого типа."""
    records = rows(name)
    assert len(records) >= 100
    per_type = Counter(span["entity_type"] for row in records for span in row["entities"])
    assert per_type == expected


def test_control_wide_regenerates_on_unseen_templates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Шаблоны train_v4 с именами из широкого корпуса (сид 304): для правил — незнакомые имена,
    для модели — невиденные шаблоны."""
    out = run_generator(
        tmp_path, monkeypatch, "--split", "control", "--count", "120", "--seed", "304"
    )
    assert out.read_bytes() == (TRAIN / "control_wide.jsonl").read_bytes()
    templates = {row["template"] for row in rows("control_wide.jsonl")}
    assert templates == {
        "control_document_proxy",
        "control_interview_home",
        "control_letter_confirm",
    }
    assert templates & {row["template"] for row in rows("train_v5.jsonl")} == set()


def test_clean_examples_have_no_entities() -> None:
    """ТЗ: тесты без персональных данных — в обучении и в трёх чистых контролях."""
    records = [
        row
        for name in (
            "train_v5.jsonl",
            "control_clean.jsonl",
            "control_exam_clean.jsonl",
            "control_exam2_clean.jsonl",
        )
        for row in rows(name)
    ]
    clean = [row for row in records if row["template"].startswith(CLEAN_PREFIXES)]
    assert len(clean) == 9 * PER_TEMPLATE + 360
    assert all(row["entities"] == [] for row in clean)
    for name in ("control_exam.jsonl", "control_exam2.jsonl"):
        assert all(len(row["entities"]) > 0 for row in rows(name))


def test_salutation_word_is_outside_person_span() -> None:
    """Слово обращения — не часть персоны: за ним через пробел идёт спан и восклицательный знак."""
    letters = [row for row in rows("train_v5.jsonl") if row["template"] == "letter_salutation"]
    assert len(letters) == PER_TEMPLATE
    for row in letters:
        person = next(span for span in row["entities"] if span["entity_id"] == "e1")
        pattern = rf"(?:Уважаем\w+|Глубокоуважаем\w+|Дорог\w+) {re.escape(person['text'])}!"
        assert re.search(pattern, row["text"])
        assert person["text"] == person["text"].strip() and len(person["text"].split()) >= 2


def test_registry_names_split_and_formats() -> None:
    with (TRAIN / "registry_v5.csv").open(encoding="utf-8", newline="") as stream:
        registry = list(csv.DictReader(stream))
    assert len(registry) == TRAIN_V4_COUNT + VARIETY_COUNT
    assert {row["split"] for row in registry} == {"train_v5"}
    exported = {row["example_id"]: row["format"] for row in registry if row["format"] != "text"}
    assert len(exported) == 30
    assert Counter(exported.values()) == {"txt": 21, "docx": 9}


def test_rules_do_not_fire_on_clean_texts() -> None:
    """ТЗ: тесты без персональных данных — правила не трогают ни один чистый текст
    (обучение, виденный контроль, оба экзамена)."""
    fired = {
        row["id"]: [span.text for span in detect(row["text"])]
        for name in (
            "train_v5.jsonl",
            "control_clean.jsonl",
            "control_exam_clean.jsonl",
            "control_exam2_clean.jsonl",
        )
        for row in rows(name)
        if row["template"].startswith(CLEAN_PREFIXES)
    }
    assert {key: value for key, value in fired.items() if value} == {}


def test_variety_files_match_dataset() -> None:
    """ТЗ: примеры и файлами TXT/DOCX — вторые 30 файлов из шаблонов разнообразия."""
    texts = {row["id"]: row["text"] for row in rows("train_v5.jsonl")}
    files = sorted(Path("dataset/files").glob("var_*"))
    assert len(files) == 30
    for path in files:
        if path.suffix == ".txt":
            assert path.read_text(encoding="utf-8") == texts[path.stem]
        else:
            document = Document(path)
            assert (
                "\n".join(paragraph.text for paragraph in document.paragraphs) == texts[path.stem]
            )
