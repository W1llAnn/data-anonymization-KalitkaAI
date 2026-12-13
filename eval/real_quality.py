"""Оценка качества на реальном документе (ДКП) — ТЗ «реальные материалы».

Запуск:
    python -m eval.real_quality --text real_local/sample_dkp.txt

Gold-спаны размечены вручную и лежат локально (real_local/, в .gitignore): текст
--text и эталон --gold «тип → значения». В репозиторий и в committed-отчёт они не
входят: отчёт хранит только счётчики, найденное сверх gold маскируется («С****** М******»).

Оцениваются все схемы сразу: rules (без модели), model (модель отдельно),
hybrid (ANONGW_NER_SCOPE=persons — по умолчанию), full (ANONGW_NER_SCOPE=full).
Порог — hits по точному совпадению нормализованного значения; всё найденное
сверх gold печатается как кандидаты в ложные срабатывания (маскированно).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

Gold = dict[str, list[str]]


def load_gold(path: Path) -> Gold:
    """Эталонные значения — из локального JSON: реальные данные в репозиторий не входят."""
    if not path.exists():
        raise SystemExit(
            f"Нет файла с эталонными значениями: {path}. Реальные значения и текст документа "
            "в репозиторий не входят — файл передаётся локально (ТЗ: «Ключи и реальные исходные "
            "тексты исключить из репозитория и логов»)."
        )
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {entity_type: [str(value) for value in values] for entity_type, values in raw.items()}


MODES = ("rules", "model", "hybrid", "full")
Found = list[tuple[str, str]]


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


def model_label(model: Path) -> str:
    """Имя модели для отчёта: каталог чекпойнта обычно называется best — берём родителя."""
    return model.parent.name if model.name == "best" else model.name


def score(found: Found, gold: Gold) -> tuple[dict[str, dict[str, int]], int, int, Found]:
    """(по типам, попаданий, всего gold, найденное сверх gold)."""
    report: dict[str, dict[str, int]] = {}
    total_gold = total_hit = 0
    for entity_type, gold_values in gold.items():
        found_values = [value for kind, value in found if kind == entity_type]
        hits = sum(
            1 for gold in gold_values if any(norm(gold) == norm(value) for value in found_values)
        )
        total_gold += len(gold_values)
        total_hit += hits
        report[entity_type] = {
            "gold": len(gold_values),
            "hit": hits,
            "found_total": len(found_values),
        }
    known = {norm(value) for values in gold.values() for value in values}
    extra = [(kind, value) for kind, value in found if norm(value) not in known]
    return report, total_hit, total_gold, extra


def build_finders(
    model: Path, threshold: float, mode: str
) -> tuple[dict[str, Callable[[str], Found]], str]:
    """Схемы оценки → функция текста → найденные (тип, значение); и подпись модели."""
    from anongw.anonymizer.rules import detect

    if mode == "rules":
        return {"rules": lambda text: _found(detect(text))}, "rules"

    from anongw.anonymizer.hybrid import HybridAnonymizer
    from anongw.anonymizer.ner_model import NerModel
    from anongw.mapping.store import InMemoryMappingStore

    ner = NerModel(str(model), threshold=threshold)
    ner.load()
    finders: dict[str, Callable[[str], Found]] = {
        "rules": lambda text: _found(detect(text)),
        "model": lambda text: _found(ner.predict(text)),
    }
    for scope in ("persons", "full"):
        hybrid = HybridAnonymizer(InMemoryMappingStore(), ner, scope=scope)
        finders["hybrid" if scope == "persons" else scope] = lambda text, h=hybrid: _found(
            h.spans(text)
        )
    if mode != "all":
        finders = {mode: finders[mode]}
    return finders, f"model={model_label(model)}, t={threshold}"


def _found(spans) -> Found:
    return [(span.entity_type.value, span.text) for span in spans]


def main() -> None:
    parser = argparse.ArgumentParser(description="Качество на реальном ДКП")
    parser.add_argument("--model", type=Path, default=Path("models/pii-v2"))
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--text", type=Path, default=Path("real_local/sample_dkp.txt"))
    parser.add_argument(
        "--gold",
        type=Path,
        default=Path("real_local/gold_sample_dkp.json"),
        help="локальный JSON «тип → значения»; в репозиторий не входит",
    )
    parser.add_argument("--mode", choices=["all", *MODES], default="all")
    parser.add_argument("--reports", type=Path, default=Path("eval/reports/real_quality.jsonl"))
    parser.add_argument(
        "--no-report", action="store_true", help="не дописывать в real_quality.jsonl"
    )
    args = parser.parse_args()

    text = args.text.read_text(encoding="utf-8")
    gold = load_gold(args.gold)
    finders, detail = build_finders(args.model, args.threshold, args.mode)

    entries = []
    for mode, finder in finders.items():
        report, hit, total_gold, extra = score(finder(text), gold)
        label = f"{mode}({detail})" if mode != "rules" else "rules"
        print(f"=== {label} ===")
        for entity_type, values in report.items():
            line = f"  {entity_type}: {values['hit']}/{values['gold']}"
            print(f"{line} (найдено всего {values['found_total']})")
        print(f"ИТОГО: {hit}/{total_gold} золотых ПДн замаскировано")
        print(f"Найдено сверх gold (FP-кандидаты): {len(extra)}")
        for kind, value in extra:
            print(f"  {kind}: {mask(value)[:60]}")
        entries.append(
            {
                "label": label,
                "hit": hit,
                "gold": total_gold,
                "extra": len(extra),
                "per_type": report,
                "recorded_at": datetime.now(UTC).isoformat(),
            }
        )

    if args.no_report:
        return
    args.reports.parent.mkdir(parents=True, exist_ok=True)
    with args.reports.open("a", encoding="utf-8", newline="\n") as stream:
        for entry in entries:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"Записано: {args.reports}")


if __name__ == "__main__":
    main()
