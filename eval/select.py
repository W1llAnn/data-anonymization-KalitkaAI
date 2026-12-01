"""Сравнение участников на контрольной выборке и выбор финальной модели.

ТЗ п.1 и п.8: правила vs NER vs комбинированный метод на отложенной выборке.
Все участники работают в символьных спанах против gold-разметки контроля.

Запуск:
    python -m eval.select --control dataset/train/control_final.jsonl \
        --model eval/checkpoints/c1-final/best
Пишет таблицу в docs/ml/selection.md и строки в eval/reports/experiments.jsonl.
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


def meets_targets(metrics: dict[str, dict[str, float]]) -> bool:
    macro = metrics.get("macro", {})
    if macro.get("recall", 0) < TARGET_RECALL or macro.get("precision", 0) < TARGET_PRECISION:
        return False
    return all(
        values["recall"] >= TARGET_RECALL_PER_TYPE
        for key, values in metrics.items()
        if key != "macro"
    )


def _as_tuples(spans) -> SpanTuples:
    return [(span.start, span.end, span.entity_type.value) for span in spans]


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение участников на контроле")
    parser.add_argument("--control", type=Path, default=Path("dataset/train/control_final.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("eval/checkpoints/c1-final/best"))
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--dataset", default="control_final-seed-304")
    parser.add_argument("--label", default="hybrid(rules+c1)")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.control.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    gold_by_example: list[tuple[str, SpanTuples]] = [
        (row["text"], [(e["start"], e["end"], e["entity_type"]) for e in row["entities"]])
        for row in rows
    ]

    from anongw.anonymizer.hybrid import HybridAnonymizer
    from anongw.anonymizer.ner_model import NerModel
    from anongw.anonymizer.rules import detect
    from anongw.mapping.sqlite_store import SqliteMappingStore

    notes: list[str] = []
    participants: dict[str, Callable[[str], SpanTuples]] = {
        "rules": lambda text: _as_tuples(detect(text)),
    }

    try:
        ner = NerModel(str(args.model), threshold=args.threshold)
        participants[f"c1-model(t={args.threshold})"] = lambda text: _as_tuples(ner.predict(text))
        store = SqliteMappingStore("eval/reports/select_tmp.db")
        hybrid = HybridAnonymizer(store, ner)
        participants[args.label] = lambda text: _as_tuples(hybrid._spans(text))
    except Exception as exc:
        notes.append(f"NER-участники недоступны: {exc}.")

    try:
        from natasha import Doc, NewsEmbedding, NewsNERTagger, Segmenter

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
    except Exception as exc:
        notes.append(
            f"Natasha недоступна ({exc}); готовый NER в сравнении представлен обученной C1."
        )

    results: dict[str, dict[str, dict[str, float]]] = {}
    for name, fn in participants.items():
        pairs = [(gold, fn(text)) for text, gold in gold_by_example]
        results[name] = prf_from_counts(aggregate_counts(pairs))

    header = (
        "| Участник | F1 macro | P macro | R macro | "
        "R ≥ 95% | R по типам ≥ 90% | P ≥ 90% | Цели ТЗ |"
    )
    lines = [
        "# Выбор финальной модели (ТЗ п.1, п.8)",
        "",
        f"Контрольная выборка: `{args.control.name}` — 120 примеров из отдельных шаблонов "
        "(в обучении не участвовали). Цели ТЗ: recall ≥ 95% (≥ 90% по типу), precision ≥ 90%.",
        "",
        header,
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, metrics in sorted(results.items(), key=lambda item: -item[1]["macro"]["f1"]):
        macro = metrics["macro"]
        per_type_ok = all(
            values["recall"] >= TARGET_RECALL_PER_TYPE
            for key, values in metrics.items()
            if key != "macro"
        )
        lines.append(
            f"| {name} | {macro['f1']:.3f} | {macro['precision']:.3f} | {macro['recall']:.3f} "
            f"| {'✅' if macro['recall'] >= TARGET_RECALL else '❌'} "
            f"| {'✅' if per_type_ok else '❌'} "
            f"| {'✅' if macro['precision'] >= TARGET_PRECISION else '❌'} "
            f"| {'✅ ПРОЙДЕНЫ' if meets_targets(metrics) else '❌'} |"
        )
    lines.append("")
    for note in notes:
        lines.append(f"Примечание: {note}")
    lines.append("")

    lines.append("## Детали по типам")
    lines.append("")
    for name, metrics in sorted(results.items()):
        lines.append(f"### {name}")
        lines.append("")
        lines.append("| Тип | P | R | F1 | support |")
        lines.append("|---|---|---|---|---|")
        for entity, values in metrics.items():
            if entity == "macro":
                continue
            lines.append(
                f"| {entity} | {values['precision']:.3f} | {values['recall']:.3f} "
                f"| {values['f1']:.3f} | {int(values['support'])} |"
            )
        lines.append("")

    selection_path = Path("docs/ml/selection.md")
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines[: 8 + len(results)]))

    report = Path("eval/reports/experiments.jsonl")
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("a", encoding="utf-8", newline="\n") as stream:
        for name, metrics in results.items():
            stream.write(
                json.dumps(
                    {
                        "participant": name,
                        "model": str(args.model) if name != "rules" else "rules",
                        "dataset": args.dataset,
                        "control_size": len(rows),
                        "metrics": metrics,
                        "meets_targets": meets_targets(metrics),
                        "recorded_at": datetime.now(UTC).isoformat(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(f"Таблица: {selection_path}; эксперименты дописаны в {report}")


if __name__ == "__main__":
    main()
