"""Задержка детектора на CPU: правила против локальной модели (docs/ml/benchmarks.md §2).

Методика:
  - одни и те же тексты растущей длины (деловые предложения с подписями);
  - три детектора: правила без модели, гибрид persons, гибрид full;
  - спаны считаются без кэша: столько модель стоит один раз на текст за запрос;
  - p50/p95 по N прогонам; текст длиннее предела сервис отклоняет — таких
    размеров в замере нет.

Запуск: python -m eval.bench_model [--runs 10] [--model models/rub-v1]
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

from anongw.anonymizer.hybrid import HybridAnonymizer
from anongw.anonymizer.ner_model import NerModel
from anongw.anonymizer.rules import detect
from anongw.contracts import Span
from anongw.mapping.store import InMemoryMappingStore

_BASE = (
    "Стороны подтвердили, что ознакомлены с условиями договора "
    "и принимают их в полном объёме без каких-либо оговорок и дополнений к тексту. "
)
_NAMES = ["Сергей Козлов", "Никита Воронин", "Алёна Шишкина", "Дмитрий Ларионов"]
_SENTENCES = (1, 5, 20, 50, 100, 150, 200, 290)
_RULE_RUNS = 50  # правила — доли миллисекунды: больше прогонов для устойчивого p95


def build_text(sentences: int) -> str:
    """Деловой текст заданной длины; каждая десятая фраза с подписью."""
    parts = []
    for index in range(sentences):
        parts.append(_BASE)
        if (index + 1) % 10 == 0 and index + 1 < sentences:
            parts.append(f"Подпись: {_NAMES[index % len(_NAMES)]}. ")
    parts.append("Подпись: Сергей Козлов.")
    return "".join(parts)


def _measure(action: Callable[[], object], runs: int) -> tuple[float, float]:
    """(p50, p95) в миллисекундах; перед замером один прогревочный прогон."""
    action()
    samples: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        action()
        samples.append((time.perf_counter() - started) * 1000)
    samples.sort()
    return statistics.median(samples), samples[int(len(samples) * 0.95) - 1]


def _num(milliseconds: float) -> str:
    return f"{milliseconds:.2f}" if milliseconds < 10 else f"{milliseconds:.0f}"


def _cell(p50: float, p95: float) -> str:
    if p50 < 1000:
        return f"{_num(p50)} / {_num(p95)} мс"
    return f"{p50 / 1000:.2f} / {p95 / 1000:.2f} с"


def _uncached(hybrids: dict[str, HybridAnonymizer], scope: str, text: str) -> list[Span]:
    """Спаны схемы scope без кэша: перед пробой предсказания сбрасываются."""
    for hybrid in hybrids.values():
        hybrid.forget()
    return hybrids[scope].spans(text)


def _format(text: str, single: bool) -> str:
    return f"{len(text)} символов" if single else f"{len(text) / 1024:.1f} КБ"


def main() -> None:
    parser = argparse.ArgumentParser(description="Задержка правил и локальной модели на CPU")
    parser.add_argument("--model", type=Path, default=Path("models/rub-v1"))
    parser.add_argument("--runs", type=int, default=10, help="прогонов на точку для модели")
    parser.add_argument("--max-tokens", type=int, default=8192, help="предел длины, как в сервисе")
    parser.add_argument(
        "--sentences",
        default=",".join(str(count) for count in _SENTENCES),
        help="размеры текста в предложениях (по умолчанию — все восемь)",
    )
    args = parser.parse_args()

    model = NerModel(str(args.model), max_tokens=args.max_tokens)
    model.load()
    # хранилище не участвует: замеряются только спаны (кэш сбрасывается перед пробой)
    hybrids = {
        scope: HybridAnonymizer(InMemoryMappingStore(), model, scope=scope)
        for scope in ("persons", "full")
    }

    print("| Текст | Токенов | Правила | Модель, `persons` | Модель, `full` |")
    print("|---|---|---|---|---|")
    for sentences in (int(part) for part in args.sentences.split(",")):
        text = build_text(sentences)
        tokens = model.count_tokens(text)
        rules = _measure(partial(detect, text), _RULE_RUNS)
        persons = _measure(partial(_uncached, hybrids, "persons", text), args.runs)
        full = _measure(partial(_uncached, hybrids, "full", text), args.runs)
        found = (
            f"<!-- найдено значений: правилами {len(detect(text))}, "
            f"моделью {len(hybrids['full'].spans(text))} -->"
        )
        print(
            f"| {_format(text, sentences == 1)} | {tokens} | {_cell(*rules)} | "
            f"{_cell(*persons)} | {_cell(*full)} | {found}"
        )


if __name__ == "__main__":
    main()
