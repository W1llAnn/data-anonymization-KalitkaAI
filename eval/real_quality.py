"""Оценка качества на реальном документе (ДКП) — ТЗ «реальные материалы».

Запуск:
    python -m eval.real_quality --model eval/checkpoints/c1-v3/best \
        --text real_local/sample_dkp.txt [--full-fio]

Gold-спаны размечены вручную. В committed-отчёт значения маскируются
(«С****** М******»); сырой текст в репозиторий не попадает (real_local/).
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

GOLD: dict[str, list[str]] = {
    "PERSON": [
        "Сидоров Михаил Иванович",
        "Иванова Мария Сергеевна",
    ],
    "ADDRESS": [
        "г.Екатеринбург, проспект Ленина, д.1, кв. 1",
        "г.Екатеринбург, ул. Гагарина, д. 14, кв. 49",
    ],
    "DOC_ID": [
        "6505 № 123456",  # паспорт продавца (через «№»)
        "6505 № 987456",  # паспорт покупателя
        "66 ХЕ № 123456",  # ПТС (буквенная серия)
        "66 АА № 654321",  # СТС (буквенная серия)
    ],
    "PHONE": [],
}


def mask(value: str) -> str:
    words = value.split()
    masked = []
    for word in words:
        if any(ch.isdigit() for ch in word):
            digits = "".join(ch if i < 2 else "•" for i, ch in enumerate(word))
            masked.append(digits)
        else:
            masked.append(word[0] + "*" * (len(word) - 1))
    return " ".join(masked)


def norm(value: str) -> str:
    return value.replace(" ", "").replace("\n", "").replace("№ ", "№").lower()


def main() -> None:
    parser = argparse.ArgumentParser(description="Качество на реальном ДКП")
    parser.add_argument("--model", type=Path, default=Path("eval/checkpoints/c1-v3/best"))
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--text", type=Path, default=Path("real_local/sample_dkp.txt"))
    parser.add_argument("--mode", choices=["model", "hybrid"], default="hybrid")
    args = parser.parse_args()

    text = args.text.read_text(encoding="utf-8")

    from anongw.anonymizer.hybrid import HybridAnonymizer
    from anongw.anonymizer.ner_model import NerModel
    from anongw.mapping.sqlite_store import SqliteMappingStore

    if args.mode == "hybrid":
        store = SqliteMappingStore("eval/reports/real_quality_tmp.db")
        anonymizer = HybridAnonymizer(store, NerModel(str(args.model), threshold=args.threshold))
        label = f"hybrid(model={args.model.name}, t={args.threshold})"
    else:
        ner = NerModel(str(args.model), threshold=args.threshold)

        class _ModelOnly:
            spans = ner.predict

        anonymizer = _ModelOnly()
        label = f"model-only({args.model.name}, t={args.threshold})"

    found = [(s.entity_type.value, s.text) for s in anonymizer.spans(text)]

    report: dict[str, dict[str, object]] = {}
    total_gold = total_hit = 0
    print(f"=== {label} ===")
    for entity_type, gold_values in GOLD.items():
        found_values = [value for kind, value in found if kind == entity_type]
        hits = 0
        for gold_value in gold_values:
            if any(norm(gold_value) == norm(found) for found in found_values):
                hits += 1
            else:
                print(f"  MISS {entity_type}: {mask(gold_value)}")
        total_gold += len(gold_values)
        total_hit += hits
        report[entity_type] = {
            "gold": len(gold_values),
            "hit": hits,
            "found_total": len(found_values),
        }
        print(f"  {entity_type}: {hits}/{len(gold_values)} (найдено всего {len(found_values)})")

    print(f"ИТОГО: {total_hit}/{total_gold} золотых ПДн замаскировано")
    print("Найдено сверх gold (FP-кандидаты):")
    for kind, value in found:
        if not any(
            norm(gold_value) == norm(value) for values in GOLD.values() for gold_value in values
        ):
            print(f"  {kind}: {mask(value)[:60]}")

    out = Path("eval/reports/real_quality.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(
            json.dumps(
                {
                    "label": label,
                    "hit": total_hit,
                    "gold": total_gold,
                    "per_type": report,
                    "recorded_at": datetime.now(UTC).isoformat(),
                },
                ensure_ascii=False,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
