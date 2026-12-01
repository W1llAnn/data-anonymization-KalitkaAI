"""Гибридный анонимизатор: строгие форматы правилами + модель для персон и адресов
(Р2; основная продакшен-конфигурация — обезличивание обученной моделью).

Приоритеты из docs/ml/marker-scheme.md §3: строгие форматы (телефоны, email,
документы) — правила с гарантированной precision; **PERSON/ADDRESS — только
обученная модель** (словарь имён в прод-конвейере не участвует; словарная
детекция персон остаётся только в rules-fallback без модели — CI/офлайн).
"""

from __future__ import annotations

from typing import Protocol

from anongw.anonymizer.persistent import PersistentAnonymizer
from anongw.anonymizer.rules import detect_strict
from anongw.contracts import EntityType, Span
from anongw.mapping.context import MarkerNumberingStore

_MODEL_TYPES = frozenset({EntityType.PERSON, EntityType.ADDRESS})


class NerPredictor(Protocol):
    """Кого умеет есть гибрид: NerModel или фальшка в тестах."""

    def predict(self, text: str) -> list[Span]: ...


class HybridAnonymizer(PersistentAnonymizer):
    """Строгие форматы правилами + находки модели на оставшемся тексте."""

    def __init__(self, store: MarkerNumberingStore, predictor: NerPredictor) -> None:
        super().__init__(store)
        self._predictor = predictor

    def _spans(self, text: str) -> list[Span]:
        from anongw.anonymizer.rules import detect_addresses

        # Строгие форматы и адресные паттерны — правилами; персоны — моделью
        rule_spans = detect_strict(text) + detect_addresses(text)
        model_spans = [
            span
            for span in self._predictor.predict(text)
            if span.entity_type in _MODEL_TYPES
            and len(span.text.strip()) >= 3  # осколки «г»/«М» — мусор от модели
            and not any(span.start < rule.end and rule.start < span.end for rule in rule_spans)
        ]
        # Осколки одной сущности рядом («Иванова Мария» + «Сергеевна») склеиваем
        merged: list[Span] = []
        for span in sorted(model_spans, key=lambda item: item.start):
            if merged and span.entity_type == merged[-1].entity_type:
                previous = merged[-1]
                gap = text[previous.end : span.start]
                if span.start - previous.end <= 1 and (gap.strip() == "" or gap == ""):
                    merged[-1] = Span(
                        previous.start, span.end, span.entity_type, text[previous.start : span.end]
                    )
                    continue
                if gap.strip() in ("и", "от", "для", "к", "у") and span.start - previous.end <= 4:
                    merged[-1] = Span(
                        previous.start, span.end, span.entity_type, text[previous.start : span.end]
                    )
                    continue
            if merged and span.start < merged[-1].end:
                continue
            merged.append(span)
        if not merged:
            return rule_spans
        return sorted(rule_spans + merged, key=lambda span: span.start)
