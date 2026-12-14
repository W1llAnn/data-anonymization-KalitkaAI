"""Сохранность полезных чисел, структуры и связей при замене (ТЗ п.8).

Замена обязана быть точечной: вне найденных значений не меняется ни один символ. Полнота
поиска меряется отдельно (eval.select); здесь — только то, что замена делает с остальным
текстом. Для схем сервиса (rules — без модели, hybrid — ANONGW_NER_SCOPE=persons, full):

- числа — доля слов с цифрами вне эталонных значений (даты, суммы, номера заказов, БИК),
  дошедших до подготовленного текста; теряются, когда заменено лишнее или спан слишком широк;
- структура — подготовленный текст совпадает с исходным, в котором ровно найденные значения
  заменены маркерами (переносы строк, пунктуация и порядок слов между маркерами те же);
- связи — доля объектов, у которых все найденные упоминания получили один маркер;
- разные объекты — доля примеров, где один маркер не достался двум объектам;
- обратная подстановка — «значения на месте»: каждый маркер заменён записью своего
  объекта, остальной текст без изменений; «дословно»: восстановленный текст совпадает с
  исходным. Дословно не получается там, где один человек записан по-разному («Младан
  Каратыгин» и «М. Каратыгин»): упоминания получают один маркер (ТЗ п.1), а подстановка
  знает одну запись на маркер — первого упоминания.

Запуск:
    python -m eval.preservation --model models/pii-v2                 # все схемы
    python -m eval.preservation --scheme rules                        # без torch
    python -m eval.preservation --control dataset/train/control_clean.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from anongw.contracts import Anonymizer, Restorer, Span

MARKER_RE = re.compile(r"\b(?:PERSON|PHONE|EMAIL|ADDRESS|DOC_ID)_\d+\b")
NUMBER_WORD = re.compile(r"\S*\d\S*")
SCHEMES = ("rules", "hybrid", "full")
# имя схемы → параметр HybridAnonymizer (scope)
MODEL_SCHEMES: tuple[tuple[str, Literal["persons", "full"]], ...] = (
    ("hybrid", "persons"),
    ("full", "full"),
)
DEFAULT_CONTROLS = (
    "dataset/train/control_final.jsonl",
    "dataset/train/control_variety.jsonl",
    "dataset/train/control_clean.jsonl",
)
Cut = tuple[int, int]


class Spanning(Anonymizer, Protocol):
    """Анонимизатор, который показывает, какие именно спаны он заменил."""

    def spans(self, text: str) -> list[Span]: ...


@dataclass
class ExampleCheck:
    """Один пример. Связи считаются только при целой структуре: иначе маркеры не с чем сравнить."""

    numbers_total: int = 0
    numbers_kept: int = 0
    structure_ok: bool = True
    links_total: int = 0
    links_kept: int = 0
    distinct_ok: bool = True
    restore_ok: bool = True  # каждый маркер заменён записью своего объекта
    restored_exact: bool = True  # восстановленный текст совпадает с исходным
    restore_difference: str = ""  # первое расхождение восстановленного текста с ожидаемым

    @property
    def lost(self) -> bool:
        """Есть хотя бы одна потеря: число, структура, связь или подстановка не по месту."""
        return not (
            self.numbers_kept == self.numbers_total
            and self.structure_ok
            and self.links_kept == self.links_total
            and self.distinct_ok
            and self.restore_ok
        )


def _split(text: str, cuts: Iterable[Cut]) -> list[str]:
    """Куски текста между вырезанными интервалами."""
    pieces, cursor = [], 0
    for start, end in cuts:
        pieces.append(text[cursor:start])
        cursor = end
    pieces.append(text[cursor:])
    return pieces


def _numbers(chunks: list[str]) -> Counter[str]:
    return Counter(word for chunk in chunks for word in NUMBER_WORD.findall(chunk))


def first_difference(source: str, restored: str) -> str:
    """Первое расхождение восстановленного текста с исходным — окно по 25 знаков вокруг."""
    position = next(
        (
            index
            for index, pair in enumerate(zip(source, restored, strict=False))
            if pair[0] != pair[1]
        ),
        min(len(source), len(restored)),
    )
    before, after = max(0, position - 25), position + 25
    return f"…{source[before:after]!r} → …{restored[before:after]!r}"


def check_example(
    source: str,
    entities: list[dict],
    replaced: list[Cut],
    prepared: str,
    restored: str,
) -> ExampleCheck:
    """Сравнить подготовленный и восстановленный текст с исходным.

    replaced — интервалы, которые схема заменила (её собственные спаны, не эталон).
    """
    check = ExampleCheck(restored_exact=restored == source)
    replaced = sorted(replaced)
    marker_cuts = [(match.start(), match.end()) for match in MARKER_RE.finditer(prepared)]
    markers = MARKER_RE.findall(prepared)

    # Структура: между заменами текст тот же — сравниваем с исходным, а не с эталоном
    check.structure_ok = len(markers) == len(replaced) and _split(source, replaced) == _split(
        prepared, marker_cuts
    )
    if check.structure_ok:
        # ожидается: на месте каждого маркера — запись первого упоминания его объекта
        first_writing: dict[str, str] = {}
        pieces, cursor = [], 0
        for (start, end), marker in zip(replaced, markers, strict=True):
            first_writing.setdefault(marker, source[start:end])
            pieces += [source[cursor:start], first_writing[marker]]
            cursor = end
        pieces.append(source[cursor:])
        check.restore_ok = restored == "".join(pieces)
    else:
        check.restore_ok = restored == source
    if not check.restored_exact:  # любое расхождение с исходным текстом
        check.restore_difference = first_difference(source, restored)

    # Числа вне эталонных значений — как множества: позиции маркеры сдвигают, слова — нет
    expected = _numbers(_split(source, [(int(s["start"]), int(s["end"])) for s in entities]))
    check.numbers_total = sum(expected.values())
    check.numbers_kept = sum((expected & _numbers(_split(prepared, marker_cuts))).values())
    if not check.structure_ok or not entities:
        return check

    # Структура цела: i-й маркер стоит на месте i-го заменённого интервала
    by_entity: dict[str, set[str]] = {}
    for span in sorted(entities, key=lambda item: int(item["start"])):
        index = next(
            (
                number
                for number, (start, end) in enumerate(replaced)
                if start < int(span["end"]) and int(span["start"]) < end
            ),
            None,
        )
        if index is not None:  # не найденное упоминание — вопрос полноты, не связей
            by_entity.setdefault(str(span["entity_id"]), set()).add(markers[index])
    check.links_total = len(by_entity)
    check.links_kept = sum(1 for used in by_entity.values() if len(used) == 1)
    owners: dict[str, set[str]] = {}
    for entity_id, used in by_entity.items():
        for marker in used:
            owners.setdefault(marker, set()).add(entity_id)
    check.distinct_ok = all(len(ids) == 1 for ids in owners.values())
    return check


def summarize(checks: list[ExampleCheck]) -> dict[str, float]:
    """Числа и доли по набору: 1.0 — без потерь."""
    count = len(checks)
    numbers_total = sum(check.numbers_total for check in checks)
    links_total = sum(check.links_total for check in checks)
    links_kept = sum(check.links_kept for check in checks)
    with_entities = sum(1 for check in checks if check.links_total)
    distinct_ok = sum(1 for check in checks if not check.links_total or check.distinct_ok)
    restored = sum(check.restored_exact for check in checks)
    restore_ok = sum(check.restore_ok for check in checks)

    def share(part: int, whole: int) -> float:
        return part / whole if whole else 1.0

    return {
        "examples": count,
        "numbers_total": numbers_total,
        "numbers_kept": sum(check.numbers_kept for check in checks),
        "numbers_share": share(sum(check.numbers_kept for check in checks), numbers_total),
        "structure_ok": sum(check.structure_ok for check in checks),
        "structure_share": share(sum(check.structure_ok for check in checks), count),
        "links_total": links_total,
        "links_kept": links_kept,
        "links_share": share(links_kept, links_total),
        "distinct_ok": distinct_ok,
        "distinct_share": share(distinct_ok, with_entities),
        "restored_exact": restored,
        "restore_ok": restore_ok,
        "restore_share": share(restore_ok, count),
        "restored_verbatim": restored,
        "verbatim_share": share(restored, count),
    }


def build_schemes(
    model: Path, threshold: float, wanted: list[str]
) -> dict[str, tuple[Spanning, Restorer]]:
    """Схемы сервиса → (анонимизатор, восстановитель); хранилище у каждой схемы своё."""
    from anongw.anonymizer.hybrid import HybridAnonymizer
    from anongw.anonymizer.ner_model import NerModel
    from anongw.anonymizer.persistent import PersistentAnonymizer
    from anongw.mapping.store import InMemoryMappingStore
    from anongw.restorer.service import MappingRestorer

    schemes: dict[str, tuple[Spanning, Restorer]] = {}
    if "rules" in wanted:
        store = InMemoryMappingStore()
        schemes["rules"] = (PersistentAnonymizer(store), MappingRestorer(store))
    if "hybrid" in wanted or "full" in wanted:
        ner = NerModel(str(model), threshold=threshold)
        ner.load()
        for name, scope in MODEL_SCHEMES:
            if name in wanted:
                store = InMemoryMappingStore()
                schemes[name] = (HybridAnonymizer(store, ner, scope=scope), MappingRestorer(store))
    return schemes


def load_examples(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def run_scheme(
    anonymizer: Spanning, restorer: Restorer, examples: list[dict], prefix: str = ""
) -> list[ExampleCheck]:
    """Прогон схемы по примерам; у каждого примера свой контекст, как у пользователей сервиса.
    prefix — имя набора: иначе первые примеры разных наборов попадают в один контекст."""
    checks: list[ExampleCheck] = []
    for number, example in enumerate(examples):
        user, context = "preservation", f"{prefix}:{number}"
        result = await anonymizer.anonymize(example["text"], user_id=user, context_id=context)
        restored = await restorer.restore(result.text, user_id=user, context_id=context)
        replaced = [(span.start, span.end) for span in anonymizer.spans(example["text"])]
        checks.append(
            check_example(example["text"], example["entities"], replaced, result.text, restored)
        )
    return checks


def describe_losses(example: dict, check: ExampleCheck) -> str:
    """Что потеряно на примере — для разбора ошибок."""
    parts = []
    if check.numbers_kept < check.numbers_total:
        parts.append(f"числа {check.numbers_kept}/{check.numbers_total}")
    if not check.structure_ok:
        parts.append("структура")
    if check.links_kept < check.links_total:
        parts.append(f"связи {check.links_kept}/{check.links_total}")
    if not check.distinct_ok:
        parts.append("разные объекты — один маркер")
    if not check.restore_ok:
        parts.append(f"подстановка не по месту: {check.restore_difference}")
    return f"{example['id']} [{example['template']}]: " + "; ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Сохранность чисел, структуры и связей (ТЗ п.8)")
    parser.add_argument(
        "--control", type=Path, action="append", help="JSONL с разметкой; можно несколько"
    )
    parser.add_argument("--model", type=Path, default=Path("models/pii-v2"))
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--scheme", choices=["all", *SCHEMES], default="all")
    parser.add_argument("--out", type=Path, default=None, help="записать отчёт (markdown) сюда")
    parser.add_argument(
        "--show-errors", type=int, default=8, help="сколько потерь показать в разборе"
    )
    args = parser.parse_args()

    wanted = list(SCHEMES) if args.scheme == "all" else [args.scheme]
    schemes = build_schemes(args.model, args.threshold, wanted)
    controls = args.control or [Path(name) for name in DEFAULT_CONTROLS]

    lines = [
        "# Сохранность полезных чисел, структуры и связей (ТЗ п.8)",
        "",
        "Замена точечная: вне найденных значений не меняется ни один символ. Структура и "
        "обратная подстановка считаются относительно того, что схема заменила, а не относительно "
        "эталона: пропуск значения — вопрос полноты поиска (eval.select), не сохранности.",
        "",
        "| Набор | Схема | Числа вне значений | Структура текста |"
        " Связи (один объект — один маркер) | Разные объекты — разные маркеры |"
        " Обратная подстановка: значения на месте | в том числе дословно |",
        "|---|---|---|---|---|---|---|---|",
    ]
    losses: list[str] = []
    for path in controls:
        examples = load_examples(path)
        for name, (anonymizer, restorer) in schemes.items():
            checks = asyncio.run(run_scheme(anonymizer, restorer, examples, path.stem))
            total = summarize(checks)
            lines.append(
                f"| {path.stem} ({total['examples']}) | {name} |"
                f" {total['numbers_kept']}/{total['numbers_total']}"
                f" ({total['numbers_share']:.2%}) |"
                f" {total['structure_ok']}/{total['examples']} |"
                f" {total['links_kept']}/{total['links_total']}"
                f" ({total['links_share']:.2%}) |"
                f" {total['distinct_ok']}/{total['examples']} |"
                f" {total['restore_ok']}/{total['examples']} |"
                f" {total['restored_verbatim']}/{total['examples']} |"
            )
            losses += [
                f"{path.stem} / {name}: {describe_losses(example, check)}"
                for example, check in zip(examples, checks, strict=True)
                if check.lost
            ]
    report = "\n".join(lines) + "\n"
    print(report)
    if losses:
        print(f"Потери ({len(losses)}), первые {min(args.show_errors, len(losses))}:")
        print("\n".join(losses[: args.show_errors]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8", newline="\n")
        print(f"Записано: {args.out}")


if __name__ == "__main__":
    main()
