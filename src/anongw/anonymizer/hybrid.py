"""Гибридный анонимизатор: обученная модель + правила (Р2).

Область модели задаёт ANONGW_NER_SCOPE (схемы и их измерения — docs/training.md §10–11):
- ``persons`` (по умолчанию): правила первыми, модель добавляет PERSON/ADDRESS
  там, где правил нет;
- ``full``: модель первая по всем пяти типам; правила (строгие форматы,
  адреса) страхуют значения, закрытые моделью не целиком; границы персон
  сверяются со словарём имён, слово-обращение («Уважаемый Иван Петров»)
  в спан не входит.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Literal, Protocol

from anongw.anonymizer.names import detect_persons
from anongw.anonymizer.persistent import PersistentAnonymizer
from anongw.anonymizer.rules import detect_addresses, detect_strict
from anongw.contracts import EntityType, Span
from anongw.mapping.context import MarkerNumberingStore

NerScope = Literal["persons", "full"]

_MODEL_TYPES = frozenset({EntityType.PERSON, EntityType.ADDRESS})
_CACHE_SIZE = 64  # предсказания — чистая функция текста; храним последние
# Слова-обращения перед именем: модель включает их в спан персон
_SALUTATIONS = (
    "уважаемый ",
    "уважаемая ",
    "уважаемые ",
    "дорогой ",
    "дорогая ",
    "дорогие ",
    "господин ",
    "госпожа ",
)


class NerPredictor(Protocol):
    """Кого умеет есть гибрид: NerModel или фальшка в тестах."""

    def predict(self, text: str) -> list[Span]: ...


def _overlaps(first: Span, second: Span) -> bool:
    return first.start < second.end and second.start < first.end


def _glue(text: str, spans: list[Span]) -> list[Span]:
    """Осколки одной сущности рядом («Иванова Мария» + «Сергеевна») склеиваем."""
    merged: list[Span] = []
    for span in sorted(spans, key=lambda item: item.start):
        if merged and span.entity_type == merged[-1].entity_type:
            previous = merged[-1]
            gap = text[previous.end : span.start]
            if span.start - previous.end <= 1 and (gap.strip() == "" or gap == ""):
                merged[-1] = _union(text, previous, span)
                continue
            if gap.strip() in ("и", "от", "для", "к", "у") and span.start - previous.end <= 4:
                merged[-1] = _union(text, previous, span)
                continue
        if merged and span.start < merged[-1].end:
            continue
        merged.append(span)
    return merged


def _union(text: str, first: Span, second: Span) -> Span:
    start, end = min(first.start, second.start), max(first.end, second.end)
    return Span(start, end, first.entity_type, text[start:end])


def _covered(rule: Span, spans: list[Span]) -> bool:
    """Спан правила закрыт находками модели от начала до конца, без просветов."""
    cursor = rule.start
    for span in sorted(spans, key=lambda item: item.start):
        if span.start > cursor:
            return False
        cursor = max(cursor, span.end)
        if cursor >= rule.end:
            return True
    return False


def _insure(model_spans: list[Span], rule_spans: list[Span]) -> list[Span]:
    """Правила — страховка находок модели.

    Находка правила уступает модели, только если модель закрыла её целиком и тем же
    типом (границы модели точнее: она не захватывает пробел перед номером). Иначе
    правило заменяет накрывающие его находки модели: обрезанный моделью номер остался
    бы с открытым началом или хвостом, а телефон, подписанный моделью как документ,
    получил бы не тот тип и, с ним, другой маркер, чем в прошлом упоминании.
    """
    result = list(model_spans)
    for rule in sorted(rule_spans, key=lambda item: (item.start, item.end)):
        overlapping = [span for span in result if _overlaps(span, rule)]
        model_agrees = _covered(rule, overlapping) and all(
            span.entity_type is rule.entity_type for span in overlapping
        )
        if not model_agrees:
            result = [span for span in result if span not in overlapping]
            result.append(rule)
    return result


class HybridAnonymizer(PersistentAnonymizer):
    """Строгие форматы правилами + находки модели на оставшемся тексте."""

    def __init__(
        self, store: MarkerNumberingStore, predictor: NerPredictor, *, scope: NerScope = "persons"
    ) -> None:
        super().__init__(store)
        self._predictor = predictor
        self._scope = scope
        self._cache: OrderedDict[str, tuple[Span, ...]] = OrderedDict()

    def _spans(self, text: str) -> list[Span]:
        # Спаны одного текста нужны дважды за запрос (выбор контекста и замена):
        # модель считается один раз. Кэш и модель общие для потоков запросов —
        # под блокировкой базового класса
        with self._detect_lock:
            cached = self._cache.get(text)
            if cached is not None:
                return list(cached)
            spans = self._detect(text)
            self._cache[text] = tuple(spans)
            if len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)
            return spans

    def forget(self) -> None:
        """Сбросить кэш предсказаний — замеры и оценка считают модель заново."""
        with self._detect_lock:
            self._cache.clear()

    def _detect(self, text: str) -> list[Span]:
        if self._scope == "full":
            return self._model_first(text)
        return self._rules_first(text)

    def _rules_first(self, text: str) -> list[Span]:
        # Строгие форматы и адресные паттерны — правилами; персоны — моделью
        rule_spans = detect_strict(text) + detect_addresses(text)
        model_spans = [
            span
            for span in self._predictor.predict(text)
            if span.entity_type in _MODEL_TYPES
            and len(span.text.strip()) >= 3  # осколки «г»/«М» — мусор от модели
            and not any(_overlaps(span, rule) for rule in rule_spans)
        ]
        merged = _glue(text, model_spans)
        return sorted(rule_spans + merged, key=lambda span: span.start)

    def _model_first(self, text: str) -> list[Span]:
        """Режим full: находки модели по всем типам; правила (строгие форматы,
        адреса) — страховка там, где модель закрыла значение не целиком."""
        model_spans = _glue(text, self._person_boundaries(text, self._predictor.predict(text)))
        insured = _insure(model_spans, detect_strict(text) + detect_addresses(text))
        return sorted(insured, key=lambda span: span.start)

    @staticmethod
    def _person_boundaries(text: str, spans: list[Span]) -> list[Span]:
        """Словарь имён правит границы персон: находка модели, внутри которой лежит
        известное словарю имя («Уважаемый Иван Петров»), сужается до имени; имя вне
        словаря — снятием слова-обращения."""
        persons = detect_persons(text)
        fixed: list[Span] = []
        for span in spans:
            if span.entity_type is not EntityType.PERSON:
                fixed.append(span)
                continue
            known = [
                person
                for person in persons
                if person != span and span.start <= person.start and person.end <= span.end
            ]
            if known:
                fixed.extend(known)
            else:
                fixed.append(_strip_salutation(span))
        return fixed


def _strip_salutation(span: Span) -> Span:
    lowered = span.text.lower()
    for salutation in _SALUTATIONS:
        if lowered.startswith(salutation):
            shift = len(salutation)
            return Span(span.start + shift, span.end, span.entity_type, span.text[shift:])
    return span
