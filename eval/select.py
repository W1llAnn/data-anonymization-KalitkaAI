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
    python -m eval.select --control <файл1>.jsonl --control <файл2>.jsonl …   # несколько выборок
Пишет таблицу в docs/ml/selection.md и строки в eval/reports/experiments.jsonl;
--out и --no-journal — для exploratory-прогонов без изменения отчётов.
С несколькими --control в документе сводка «выборка × участник» и раздел на каждую выборку.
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
    "--count 120 --seed 304 --out <файл>.jsonl --registry <файл>.csv` — он лежит в репозитории "
    "как `control_wide`; результаты на нём — docs/training.md §11."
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
        "false_on_clean": result.get("false_on_clean", 0),
        "meets_targets": passes(result),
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
    """Отчёт по одной выборке: таблица, как её читать, метрики по типам."""
    all_clean = entities == 0
    lines = [
        "# Выбор финальной модели (ТЗ п.1, п.8)",
        "",
        f"Выборка: `{source}` ({dataset}) — {size} примеров, {entities} сущностей. "
        "Цели ТЗ: recall ≥ 95% (≥ 90% по типу), precision ≥ 90%.",
        "",
        *table_lines(results, [], all_clean=all_clean),
    ]

    lines.append("## Как читать таблицу")
    lines.append("")
    lines.extend(f"- {note}" for note in _READING_NOTES)
    if names_from_pool:
        lines.append(f"- {_POOL_NOTE}")
    if all_clean:
        lines.append(
            "- Все тексты выборки без персональных данных: любая находка ложна. Цель ТЗ "
            "(precision ≥ 90 %) выполнена только при нуле находок; F1 не считается."
        )
    elif clean_texts:
        lines.append(
            f"- В выборке {clean_texts} текстов без персональных данных: всё найденное в них — "
            "столбец «Ложные на чистых текстах»."
        )
    else:
        lines.append(
            "- В выборке нет текстов без персональных данных — ложные срабатывания на "
            "«чистых» текстах этой таблицей не измеряются."
        )
    lines.append("")

    lines.extend(detail_lines(results))
    return lines


def table_lines(
    results: dict[str, dict], notes: list[str], *, all_clean: bool = False
) -> list[str]:
    """Таблица участников одной выборки. В выборке без единой сущности любая находка
    ложна: там считается только число находок, цели ТЗ (precision) — ноль находок."""
    lines = [
        "| Участник | F1 macro | P macro | R macro | Утечки | Лишние символы | "
        "Ложные на чистых текстах | R ≥ 95% | R по типам ≥ 90% | P ≥ 90% | Цели ТЗ |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def order(item: tuple[str, dict]) -> int | float:
        return item[1].get("false_on_clean", 0) if all_clean else -item[1]["metrics"]["macro"]["f1"]

    for name, result in sorted(results.items(), key=order):
        metrics = result["metrics"]
        macro = metrics["macro"]
        false_on_clean = result.get("false_on_clean", 0)
        if all_clean:
            passed = "✅ ПРОЙДЕНЫ" if false_on_clean == 0 else "❌"
            lines.append(
                f"| {name} | — | — | — | 0 | {result['overmasked_chars']} "
                f"| {false_on_clean} | — | — | — | {passed} |"
            )
            continue
        per_type_ok = all(
            values["recall"] >= TARGET_RECALL_PER_TYPE
            for key, values in metrics.items()
            if key != "macro"
        )
        lines.append(
            f"| {name} | {macro['f1']:.3f} | {macro['precision']:.3f} | {macro['recall']:.3f} "
            f"| {result['leaks']} | {result['overmasked_chars']} | {false_on_clean} "
            f"| {'✅' if macro['recall'] >= TARGET_RECALL else '❌'} "
            f"| {'✅' if per_type_ok else '❌'} "
            f"| {'✅' if macro['precision'] >= TARGET_PRECISION else '❌'} "
            f"| {'✅ ПРОЙДЕНЫ' if meets_targets(metrics) else '❌'} |"
        )
    lines.append("")
    for note in notes:
        lines.append(f"Примечание: {note}")
    if notes:
        lines.append("")
    return lines


def detail_lines(results: dict[str, dict], level: int = 2) -> list[str]:
    """P / R / F1 по типам для каждого участника; level — уровень заголовка раздела."""
    lines = [f"{'#' * level} Детали по типам", ""]
    for name, result in sorted(results.items()):
        lines.append(f"{'#' * (level + 1)} {name}")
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


def passes(result: dict) -> bool:
    """Цели ТЗ для строки результата: на выборке без сущностей — ноль находок."""
    if result.get("all_clean", False):
        return result.get("false_on_clean", 0) == 0
    return meets_targets(result["metrics"])


def _cell(result: dict) -> str:
    """Клетка сводки: F1 macro и утечки в скобках; на выборке без сущностей —
    число ложных находок."""
    if result.get("all_clean", False):
        false = result.get("false_on_clean", 0)
        return f"{false} ложных ❌" if false else "0 ложных"
    return f"{result['metrics']['macro']['f1']:.3f} ({result['leaks']})" + (
        "" if passes(result) else " ❌"
    )


def render_summary(sections: list[dict]) -> list[str]:
    """Сводка по нескольким выборкам: строка — выборка, столбец — участник."""
    names: list[str] = []
    for section in sections:
        names += [name for name in section["results"] if name not in names]
    lines = [
        "| Набор | Примеров | Сущностей | " + " | ".join(names) + " |",
        "|---|---|---|" + "---|" * len(names),
    ]
    for section in sections:
        cells = [
            "—" if name not in section["results"] else _cell(section["results"][name])
            for name in names
        ]
        lines.append(
            f"| `{section['dataset']}` | {section['size']} | {section['entities']} | "
            + " | ".join(cells)
            + " |"
        )
    return lines


def render_document(sections: list[dict], notes: list[str]) -> list[str]:
    """Одна выборка — прежний документ; несколько — сводка и раздел на каждую."""
    if len(sections) == 1:
        section = sections[0]
        return render_table(
            section["results"],
            dataset=section["dataset"],
            source=section["source"],
            size=section["size"],
            entities=section["entities"],
            notes=notes,
            names_from_pool=section["names_from_pool"],
            clean_texts=section["clean_texts"],
        )
    lines = [
        "# Сравнение методов на отложенных выборках (ТЗ п.1, п.8)",
        "",
        "Строгий спан, macro F1; в скобках — утечки (эталонные сущности, у которых остался "
        "открытым хоть один символ). ❌ — цели ТЗ не выполнены: recall ≥ 95 %, recall ≥ 90 % "
        "по каждому типу, precision ≥ 90 % одновременно; на выборке без сущностей любая "
        "находка ложна, цель — ноль находок.",
        "",
        "## Сводка",
        "",
        *render_summary(sections),
        "",
    ]
    for note in notes:
        lines.append(f"Примечание: {note}")
    if notes:
        lines.append("")
    for section in sections:
        lines += [
            f"## {section['dataset']}",
            "",
            f"`{section['source']}` — {section['size']} примеров, {section['entities']} "
            "сущностей. Цели ТЗ: recall ≥ 95% (≥ 90% по типу), precision ≥ 90%.",
            "",
            *table_lines(section["results"], [], all_clean=section["entities"] == 0),
            *detail_lines(section["results"], level=3),
        ]
    lines += ["## Как читать таблицы", ""]
    lines += [f"- {note}" for note in _READING_NOTES]
    for section in sections:
        if section["names_from_pool"]:
            lines.append(f"- `{section['dataset']}`: {_POOL_NOTE}")
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение участников на контроле")
    parser.add_argument(
        "--control",
        type=Path,
        action="append",
        default=None,
        help="выборка с разметкой; можно указать несколько раз (по умолчанию control_final)",
    )
    parser.add_argument("--model", type=Path, default=Path("models/pii-v2"))
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument(
        "--dataset",
        default="",
        help="метка выборки в журнале (по умолчанию — имя файла); только для одной выборки",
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

    controls = args.control or [Path("dataset/train/control_final.jsonl")]
    if args.dataset and len(controls) > 1:
        parser.error("--dataset задаётся вместе с одной выборкой --control")
    participants, notes = build_participants(
        args.model,
        args.threshold,
        with_model=not args.no_model,
        with_natasha=not args.no_natasha,
    )

    sections: list[dict] = []
    for control in controls:
        rows = [
            json.loads(line)
            for line in control.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if args.limit:
            rows = rows[: args.limit]
        gold_by_example: list[tuple[str, SpanTuples]] = [
            (row["text"], [(e["start"], e["end"], e["entity_type"]) for e in row["entities"]])
            for row in rows
        ]
        results: dict[str, dict] = {}
        all_clean = all(not gold for _, gold in gold_by_example)
        for name, participant in participants.items():
            pairs = [(gold, participant(text)) for text, gold in gold_by_example]
            leaks = extra = false_on_clean = 0
            for gold, found in pairs:
                example_leaks, example_extra = leak_and_extra(gold, found)
                leaks += example_leaks
                extra += example_extra
                if not gold:  # текст без персональных данных: каждая находка — ложная
                    false_on_clean += len(found)
            results[name] = {
                "metrics": prf_from_counts(aggregate_counts(pairs)),
                "leaks": leaks,
                "overmasked_chars": extra,
                "false_on_clean": false_on_clean,
                "all_clean": all_clean,
            }
        sections.append(
            {
                "dataset": args.dataset or control.stem,
                "source": control.name,
                "size": len(rows),
                "entities": sum(len(gold) for _, gold in gold_by_example),
                "results": results,
                # единственный контроль из пула словаря — штатный; сгенерированные
                # заново берут имена из широкого корпуса
                "names_from_pool": control.name == "control_final.jsonl",
                "clean_texts": sum(1 for _, gold in gold_by_example if not gold),
            }
        )

    lines = render_document(sections, notes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines[:10]))

    if not args.no_journal:
        report = Path("eval/reports/experiments.jsonl")
        report.parent.mkdir(parents=True, exist_ok=True)
        recorded_at = datetime.now(UTC).isoformat()
        with report.open("a", encoding="utf-8", newline="\n") as stream:
            for section in sections:
                for name, result in section["results"].items():
                    entry = journal_entry(
                        name,
                        result,
                        model=args.model,
                        threshold=args.threshold,
                        dataset=section["dataset"],
                        size=section["size"],
                        recorded_at=recorded_at,
                    )
                    stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(f"Таблица: {args.out}; эксперименты дописаны в {report}")
    else:
        print(f"Таблица: {args.out}")


if __name__ == "__main__":
    main()
