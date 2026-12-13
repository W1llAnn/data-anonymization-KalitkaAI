"""Сравнение участников на контрольной выборке и выбор финальной модели.

ТЗ п.1 и п.8: правила vs NER vs комбинированный метод на отложенной выборке.
Все участники работают в символьных спанах против gold-разметки контроля.

Участники:
- rules — правила без модели (строгие форматы + адреса + словарь имён);
- natasha — готовый NER (slovnet: умеет только имена и локации);
- model — обученная модель отдельно, все пять типов;
- hybrid(persons) — схема по умолчанию: правила + модель по PERSON/ADDRESS;
- hybrid(full) — ANONGW_NER_SCOPE=full: модель по всем типам, правила — страховка.

Помимо строгих спанов считаются утечки (сущности, у которых хоть один символ
остался открытым) и лишняя маскировка (символы в спанах вне разметки).

Запуск:
    python -m eval.select --control dataset/train/control_final.jsonl
Пишет таблицу в docs/ml/selection.md и строки в eval/reports/experiments.jsonl;
--out и --no-journal — для exploratory-прогонов без изменения отчётов.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from eval.metrics import _prf

# Цели ТЗ п.8
TARGET_RECALL = 0.95
TARGET_RECALL_PER_TYPE = 0.90
TARGET_PRECISION = 0.90

SpanTuples = list[tuple[int, int, str]]
Counts = dict[str, dict[str, int]]
Participant = Callable[[str], SpanTuples]
_MODEL_USERS = frozenset({"model", "hybrid(persons)", "hybrid(full)"})

# Как читать таблицу: без этих оговорок вывод из неё переворачивается
_READING_NOTES = (
    "Метрики — по строгому спану: сущность засчитана только при точном совпадении начала, "
    "конца и типа.",
    "**Утечки** — эталонные сущности, у которых остался открыт хоть один символ (тип "
    "закрывшего спана не важен: закрытый текст наружу не уходит); **лишние символы** — "
    "закрыты предсказанием вне разметки.",
    "`model` — обученная модель отдельно, все пять типов; `hybrid(persons)` — значение "
    "по умолчанию в коде; `hybrid(full)` — рекомендуемая схема (`ANONGW_NER_SCOPE=full`, "
    "задана в docker-compose.yml и .env.example). Схемы — docs/training.md §10.",
    "«Цели ТЗ» — recall ≥ 95 %, recall ≥ 90 % по каждому типу и precision ≥ 90 % одновременно.",
)
_POOL_NOTE = (
    "Имена этой выборки взяты из пула, которым построен словарь правил, — правила знают "
    "здесь каждую персону. Проверка на незнакомых именах — контроль, сгенерированный "
    "текущим генератором с широким корпусом: `python -m dataset.generator --split control "
    "--count 120 --seed 304 --out <файл>.jsonl --registry <файл>.csv`; результаты на нём — "
    "docs/training.md §11.2."
)


def _span_counts(gold: SpanTuples, found: SpanTuples) -> Counts:
    """tp/fp/fn по точному совпадению (начало, конец, тип) в пределах ОДНОГО примера."""
    counts: Counts = {}

    def bucket(entity: str) -> dict[str, int]:
        return counts.setdefault(entity, {"tp": 0, "fp": 0, "fn": 0})

    gold_set, found_set = set(gold), set(found)
    for span in gold_set & found_set:
        bucket(span[2])["tp"] += 1
    for span in found_set - gold_set:
        bucket(span[2])["fp"] += 1
    for span in gold_set - found_set:
        bucket(span[2])["fn"] += 1
    return counts


def aggregate_counts(pairs: list[tuple[SpanTuples, SpanTuples]]) -> Counts:
    """Сумма tp/fp/fn по всем примерам: одинаковые позиции в разных текстах
    не схлопываются — метрики считаются по каждому примеру отдельно."""
    total: Counts = {}

    def bucket(entity: str) -> dict[str, int]:
        return total.setdefault(entity, {"tp": 0, "fp": 0, "fn": 0})

    for gold, found in pairs:
        for entity, counts in _span_counts(gold, found).items():
            for key, value in counts.items():
                bucket(entity)[key] += value
    return total


def prf_from_counts(counts: Counts) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for entity, item in sorted(counts.items()):
        precision, recall, f1 = _prf(item["tp"], item["fp"], item["fn"])
        result[entity] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": item["tp"] + item["fn"],
        }
    macro = {
        key: round(sum(values[key] for values in result.values()) / len(result), 4)
        if result
        else 0.0
        for key in ("precision", "recall", "f1")
    }
    result["macro"] = macro
    return result


def span_prf(gold: SpanTuples, found: SpanTuples) -> dict[str, dict[str, float]]:
    """Метрики одной пары «gold / found» (один пример)."""
    return prf_from_counts(_span_counts(gold, found))


def _uncovered(start: int, end: int, covers: list[tuple[int, int]]) -> int:
    """Сколько символов полуинтервала [start, end) не закрыто отсортированными covers."""
    cursor, total = start, 0
    for cover_start, cover_end in covers:
        if cover_end <= cursor:
            continue
        if cover_start >= end:
            break
        total += max(0, min(cover_start, end) - cursor)
        cursor = max(cursor, cover_end)
    return total + max(0, end - cursor)


def leak_and_extra(gold: SpanTuples, found: SpanTuples) -> tuple[int, int]:
    """Один пример: (число утёкших сущностей, число лишних символов маскировки).

    Утекла сущность, у которой остался открытым хоть один символ — тип
    закрывающего спана не важен: закрытый текст наружу не уходит. Лишние
    символы — найденные, но не входящие ни в одну сущность разметки.
    """
    found_ranges = sorted((start, end) for start, end, _ in found)
    gold_ranges = sorted((start, end) for start, end, _ in gold)
    leaks = sum(1 for start, end in gold_ranges if _uncovered(start, end, found_ranges))
    extra = sum(_uncovered(start, end, gold_ranges) for start, end in found_ranges)
    return leaks, extra


def meets_targets(metrics: dict[str, dict[str, float]]) -> bool:
    macro = metrics.get("macro", {})
    if macro.get("recall", 0) < TARGET_RECALL or macro.get("precision", 0) < TARGET_PRECISION:
        return False
    return all(
        values["recall"] >= TARGET_RECALL_PER_TYPE
        for key, values in metrics.items()
        if key != "macro"
    )


def journal_entry(
    name: str,
    result: dict,
    *,
    model: Path,
    threshold: float,
    dataset: str,
    size: int,
    recorded_at: str,
) -> dict:
    """Строка журнала: путь к модели и порог — только у тех, кто их использует."""
    entry: dict = {
        "participant": name,
        "model": str(model) if name in _MODEL_USERS else name,
        "dataset": dataset,
        "control_size": size,
        "metrics": result["metrics"],
        "leaks": result["leaks"],
        "overmasked_chars": result["overmasked_chars"],
        "meets_targets": meets_targets(result["metrics"]),
        "recorded_at": recorded_at,
    }
    if name in _MODEL_USERS:
        entry["threshold"] = threshold
    return entry


def _as_tuples(spans) -> SpanTuples:
    return [(span.start, span.end, span.entity_type.value) for span in spans]


def build_participants(
    model: Path,
    threshold: float,
    *,
    with_model: bool = True,
    with_natasha: bool = True,
) -> tuple[dict[str, Participant], list[str]]:
    """Участники сравнения и примечания о тех, кто недоступен в этом окружении."""
    from anongw.anonymizer.rules import detect

    notes: list[str] = []
    participants: dict[str, Participant] = {"rules": lambda text: _as_tuples(detect(text))}

    if with_model:
        try:
            from anongw.anonymizer.hybrid import HybridAnonymizer
            from anongw.anonymizer.ner_model import NerModel
            from anongw.mapping.store import InMemoryMappingStore

            ner = NerModel(str(model), threshold=threshold)
            ner.load()
        except Exception as exc:  # noqa: BLE001 — отсутствие torch/чекпойнта не должно ломать правила
            notes.append(f"Модель {model} недоступна ({exc!r}).")
        else:
            participants["model"] = lambda text: _as_tuples(ner.predict(text))
            for scope in ("persons", "full"):
                hybrid = HybridAnonymizer(InMemoryMappingStore(), ner, scope=scope)
                participants[f"hybrid({scope})"] = lambda text, h=hybrid: _as_tuples(h.spans(text))

    if with_natasha:
        try:
            from natasha import Doc, NewsEmbedding, NewsNERTagger, Segmenter
        except Exception as exc:  # noqa: BLE001 — пакет факультативный
            notes.append(f"Natasha недоступна ({exc!r}): готовый NER не участвует.")
        else:
            segmenter = Segmenter()
            tagger = NewsNERTagger(NewsEmbedding())
            label_map = {"PER": "PERSON", "LOC": "ADDRESS"}

            def natasha_spans(text: str) -> SpanTuples:
                doc = Doc(text)
                doc.segment(segmenter)
                doc.tag_ner(tagger)
                return [
                    (span.start, span.stop, label_map.get(span.type, "OTHER")) for span in doc.spans
                ]

            participants["natasha"] = natasha_spans
    return participants, notes


def render_table(
    results: dict[str, dict],
    *,
    dataset: str,
    source: str,
    size: int,
    entities: int,
    notes: list[str],
    names_from_pool: bool = False,
    clean_texts: int = 0,
) -> list[str]:
    header = (
        "| Участник | F1 macro | P macro | R macro | Утечки | Лишние символы | "
        "R ≥ 95% | R по типам ≥ 90% | P ≥ 90% | Цели ТЗ |"
    )
    lines = [
        "# Выбор финальной модели (ТЗ п.1, п.8)",
        "",
        f"Выборка: `{source}` ({dataset}) — {size} примеров, {entities} сущностей. "
        "Цели ТЗ: recall ≥ 95% (≥ 90% по типу), precision ≥ 90%.",
        "",
        header,
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, result in sorted(
        results.items(), key=lambda item: -item[1]["metrics"]["macro"]["f1"]
    ):
        metrics = result["metrics"]
        macro = metrics["macro"]
        per_type_ok = all(
            values["recall"] >= TARGET_RECALL_PER_TYPE
            for key, values in metrics.items()
            if key != "macro"
        )
        lines.append(
            f"| {name} | {macro['f1']:.3f} | {macro['precision']:.3f} | {macro['recall']:.3f} "
            f"| {result['leaks']} | {result['overmasked_chars']} "
            f"| {'✅' if macro['recall'] >= TARGET_RECALL else '❌'} "
            f"| {'✅' if per_type_ok else '❌'} "
            f"| {'✅' if macro['precision'] >= TARGET_PRECISION else '❌'} "
            f"| {'✅ ПРОЙДЕНЫ' if meets_targets(metrics) else '❌'} |"
        )
    lines.append("")
    if notes:
        for note in notes:
            lines.append(f"Примечание: {note}")
        lines.append("")

    lines.append("## Как читать таблицу")
    lines.append("")
    lines.extend(f"- {note}" for note in _READING_NOTES)
    if names_from_pool:
        lines.append(f"- {_POOL_NOTE}")
    if clean_texts == 0:
        lines.append(
            "- В выборке нет текстов без персональных данных — ложные срабатывания на "
            "«чистых» текстах этой таблицей не измеряются."
        )
    lines.append("")

    lines.append("## Детали по типам")
    lines.append("")
    for name, result in sorted(results.items()):
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| Тип | P | R | F1 | support |")
        lines.append("|---|---|---|---|---|")
        for entity, values in result["metrics"].items():
            if entity == "macro":
                continue
            lines.append(
                f"| {entity} | {values['precision']:.3f} | {values['recall']:.3f} "
                f"| {values['f1']:.3f} | {int(values['support'])} |"
            )
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение участников на контроле")
    parser.add_argument("--control", type=Path, default=Path("dataset/train/control_final.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("models/rub-v1"))
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument(
        "--dataset", default="", help="метка выборки в журнале (по умолчанию — имя файла)"
    )
    parser.add_argument("--label", default="", help="не используется: набор участников фиксирован")
    parser.add_argument("--out", type=Path, default=Path("docs/ml/selection.md"))
    parser.add_argument(
        "--no-journal", action="store_true", help="не дописывать в experiments.jsonl"
    )
    parser.add_argument(
        "--no-natasha", action="store_true", help="без готового NER (не грузит slovnet)"
    )
    parser.add_argument(
        "--no-model", action="store_true", help="только правила и Natasha (без torch)"
    )
    parser.add_argument("--limit", type=int, default=0, help="первые N примеров выборки")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.control.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        rows = rows[: args.limit]
    gold_by_example: list[tuple[str, SpanTuples]] = [
        (row["text"], [(e["start"], e["end"], e["entity_type"]) for e in row["entities"]])
        for row in rows
    ]
    dataset = args.dataset or args.control.stem
    participants, notes = build_participants(
        args.model,
        args.threshold,
        with_model=not args.no_model,
        with_natasha=not args.no_natasha,
    )

    results: dict[str, dict] = {}
    for name, participant in participants.items():
        pairs = [(gold, participant(text)) for text, gold in gold_by_example]
        leaks = extra = 0
        for gold, found in pairs:
            example_leaks, example_extra = leak_and_extra(gold, found)
            leaks += example_leaks
            extra += example_extra
        results[name] = {
            "metrics": prf_from_counts(aggregate_counts(pairs)),
            "leaks": leaks,
            "overmasked_chars": extra,
        }

    lines = render_table(
        results,
        dataset=dataset,
        source=args.control.name,
        size=len(rows),
        entities=sum(len(gold) for _, gold in gold_by_example),
        notes=notes,
        # единственный контроль из пула словаря — штатный; сгенерированные заново берут
        # имена из широкого корпуса
        names_from_pool=args.control.name == "control_final.jsonl",
        clean_texts=sum(1 for _, gold in gold_by_example if not gold),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines[: 8 + len(results)]))

    if not args.no_journal:
        report = Path("eval/reports/experiments.jsonl")
        report.parent.mkdir(parents=True, exist_ok=True)
        with report.open("a", encoding="utf-8", newline="\n") as stream:
            for name, result in results.items():
                entry = journal_entry(
                    name,
                    result,
                    model=args.model,
                    threshold=args.threshold,
                    dataset=dataset,
                    size=len(rows),
                    recorded_at=datetime.now(UTC).isoformat(),
                )
                stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"Таблица: {args.out}; эксперименты дописаны в {report}")
    else:
        print(f"Таблица: {args.out}")


if __name__ == "__main__":
    main()
