"""Анонимизатор с хранилищем соответствий (Р5) и гибрид на его основе (Р2).

PersistentAnonymizer: только правила. HybridAnonymizer (hybrid.py) переопределяет
_spans, добавляя находки модели. Оба: сквозная нумерация маркеров в контексте,
пары «маркер → значение» переживают запрос — на них работает подстановка.
"""

from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import Iterable, Iterator

from anongw.anonymizer.names import lexemes
from anongw.anonymizer.normalize import normalize_value
from anongw.anonymizer.rules import detect
from anongw.contracts import AnonymizationResult, EntityType, Marker, Span
from anongw.mapping.context import MarkerNumberingStore
from anongw.restorer.service import MARKER_RE

_INITIAL = re.compile(r"^[А-ЯЁA-Zа-яёa-z]\.$")  # «М.»
_PREFIX = 2  # первые буквы слова — ключ поиска персон; формы сверяются дальше
Tokens = list[tuple[str, str]]  # запись персоны: («word», «Каратыгину»), («initial», «м»)
_EDGE = " \t\r\n\u00a0,;:()\"'«»"  # снято с краёв спана, обрезанного по маркеру


def _parts(value: str) -> Tokens:
    """Слова в исходном виде и буквы инициалов — в порядке записи."""
    tokens: Tokens = []
    for token in value.split():
        if _INITIAL.match(token):
            tokens.append(("initial", token[0].lower()))
        else:
            tokens.append(("word", token))
    return tokens


def _words(tokens: Tokens) -> list[str]:
    return [text for kind, text in tokens if kind == "word"]


def _prefix(word: str) -> str:
    """Начало слова без последней буквы (для коротких слов): «Лоту» и «Лота» ищутся
    в одном отделе. Две буквы, а не больше: редкое отчество меняет третью («Вившей» /
    «Вила»)."""
    return word.lower().replace("ё", "е")[: min(_PREFIX, len(word) - 1)]


def _same_word(first: str, second: str) -> bool:
    """Одно слово в разных формах: точное совпадение или общая нормальная форма
    среди разборов. «Олегу» и «Олеговне» — разные слова."""
    return first.lower() == second.lower() or bool(lexemes(first) & lexemes(second))


def _matched(mention: list[str], known: list[str]) -> list[int] | None:
    """Номера слов известной записи, соответствующих словам упоминания (по одному
    на слово), или None — какого-то слова в известной записи нет."""
    rest = list(enumerate(known))
    taken: list[int] = []
    for word in mention:
        found = next(((number, other) for number, other in rest if _same_word(word, other)), None)
        if found is None:
            return None
        rest.remove(found)
        taken.append(found[0])
    return taken


def _fits(initials: list[str], letters: Iterator[str]) -> bool:
    """Инициалы выбираются из букв по порядку: каждый следующий — правее предыдущего."""
    return all(any(letter == initial for letter in letters) for initial in initials)


def _covers(full: Tokens, short: Tokens) -> bool:
    """short — та же запись в сокращённом или том же виде: все её слова есть в full,
    и каждому инициалу short отвечает буква full — его инициал или слово, которого
    в short нет («И. И. Аленин» ← «Иоганнес Иоганнесович Аленин»; «К. И.» из «И. К.»
    не получается)."""
    full_words = _words(full)
    short_words = _words(short)
    if not short_words:
        return False
    taken = _matched(short_words, full_words)
    if taken is None:
        return False
    # буквы full по порядку: инициал — своя буква; слово — первая буква, если оно не досталось short
    letters: list[str] = []
    position = 0
    for kind, text in full:
        if kind == "initial":
            letters.append(text)
            continue
        if position not in taken:
            letters.append(text[0].lower())
        position += 1
    initials = [text for kind, text in short if kind == "initial"]
    return _fits(initials, iter(letters))


def same_person(known: str, mention: str) -> bool:
    """Две записи одного человека (исходные написания): одна — сокращение или полное
    развёртывание другой.

    «Фавстина Чеберева» и «Ф. Чеберева», «Младан Каратыгин» и «Каратыгину» — один
    человек; «Олегу» и «Олеговне Марии» — разные: слово должно совпасть, а не входить
    в другое слово.
    """
    return _covers(_parts(known), _parts(mention)) or _covers(_parts(mention), _parts(known))


class PersonIndex:
    """Персон контекста — по началу слов их записей: сокращённое упоминание ищет своего
    человека среди тех, у кого есть похожее слово (ТЗ п.1: повторные упоминания —
    один маркер). Подходит ровно один — берём его маркер; ни одного или несколько —
    у упоминания свой маркер."""

    def __init__(self, persons: Iterable[Marker] = ()) -> None:
        self._by_prefix: dict[str, list[Marker]] = {}
        for marker in persons:
            self.add(marker)

    def add(self, marker: Marker) -> None:
        for word in _words(_parts(marker.original_value)):
            self._by_prefix.setdefault(_prefix(word), []).append(marker)

    def find(self, mention: str) -> Marker | None:
        candidates = {
            id(marker): marker
            for word in _words(_parts(mention))
            for marker in self._by_prefix.get(_prefix(word), ())
        }
        matches = [
            marker for marker in candidates.values() if same_person(marker.original_value, mention)
        ]
        return matches[0] if len(matches) == 1 else None


def outside_markers(text: str, spans: list[Span]) -> list[Span]:
    """Маркеры в присланном тексте — служебные лексемы сервиса (прошлый ход диалога), их нельзя
    маркировать заново: модель принимала их за персоны — целиком или по одному слову типа — и
    «Уважаемый PERSON_1! Телефон для связи PHONE_1.» уходило модели как «…PERSON_2! …PERSON_3.»,
    а после подстановки клиент получал маркеры вместо значений. Часть спана, попавшая на маркер,
    отбрасывается; от остатка отрезаются пробелы и знаки; спан целиком внутри маркера исчезает."""
    occupied = [match.span() for match in MARKER_RE.finditer(text)]
    if not occupied:
        return spans
    kept: list[Span] = []
    for span in spans:
        pieces: list[tuple[int, int]] = [(span.start, span.end)]
        for mark_start, mark_end in occupied:
            remaining: list[tuple[int, int]] = []
            for start, end in pieces:
                if start >= mark_end or end <= mark_start:  # этот маркер не задет
                    remaining.append((start, end))
                    continue
                if start < mark_start:
                    remaining.append((start, mark_start))
                if end > mark_end:
                    remaining.append((mark_end, end))
            pieces = remaining
        for start, end in pieces:
            value = text[start:end]
            left = len(value) - len(value.lstrip(_EDGE))
            right = len(value.rstrip(_EDGE))
            if left < right:
                start, end = start + left, start + right
                kept.append(Span(start, end, span.entity_type, text[start:end]))
    return kept


class PersistentAnonymizer:
    """Правила (строгие форматы + адреса + словарь имён) + хранилище."""

    def __init__(self, store: MarkerNumberingStore) -> None:
        self._store = store
        # Детекция выполняется вне цикла событий (find_spans), и запросы приходят
        # одновременно — правила, словари и модель общие, одна детекция в момент времени
        self._detect_lock = threading.Lock()

    def _spans(self, text: str) -> list[Span]:
        with self._detect_lock:
            return detect(text)

    def spans(self, text: str) -> list[Span]:
        """Публичный доступ к спанам — вход resolve_context (консистентность)."""
        return outside_markers(text, self._spans(text))

    async def find_spans(self, text: str) -> list[Span]:
        """Спаны вне цикла событий: с моделью детекция идёт секунды, и всё это время
        цикл должен обслуживать другие запросы (health, короткие тексты)."""
        spans = await asyncio.to_thread(self._spans, text)
        return outside_markers(text, spans)

    async def anonymize(self, text: str, *, user_id: str, context_id: str) -> AnonymizationResult:
        spans = await self.find_spans(text)
        normalized = [normalize_value(span.text, span.entity_type) for span in spans]
        # Три обращения к хранилищу на текст вместо четырёх на каждое значение:
        # известные маркеры, старт нумерации, пакетная запись
        known = await self._store.get_by_values(user_id, context_id, normalized)
        kinds = sorted({str(span.entity_type.value) for span in spans})
        numbers = await self._store.max_marker_numbers(user_id, context_id, kinds)
        persons: PersonIndex | None = None  # персоны контекста — если понадобится

        replacements: list[tuple[int, int, Marker]] = []
        created: dict[str, Marker] = {}
        fresh: list[Marker] = []
        for span, value in zip(spans, normalized, strict=True):
            marker = known.get(value)
            if marker is None and span.entity_type == EntityType.PERSON:
                if (
                    persons is None
                ):  # маркеры текста попадут в хранилище в конце — свои добавляются ниже
                    stored = await self._store.list_context(user_id, context_id)
                    persons = PersonIndex(m for m in stored if m.entity_type == EntityType.PERSON)
                marker = persons.find(span.text)
                if marker is not None:
                    known[value] = marker
            if marker is None:
                kind = str(span.entity_type.value)
                numbers[kind] = numbers.get(kind, 0) + 1
                marker = Marker(
                    marker=f"{kind}_{numbers[kind]}",
                    entity_type=span.entity_type,
                    original_value=span.text,
                    normalized_value=value,
                )
                known[value] = marker  # повтор в том же тексте — тот же маркер
                created[value] = marker
                fresh.append(marker)
                if persons is not None:
                    persons.add(marker)
            replacements.append((span.start, span.end, marker))
        await self._store.put_many(user_id, context_id, fresh)

        # Спаны слева направо и не пересекаются — собираем текст за один проход
        pieces: list[str] = []
        cursor = 0
        for start, end, marker in replacements:
            pieces += [text[cursor:start], marker.marker]
            cursor = end
        pieces.append(text[cursor:])

        return AnonymizationResult("".join(pieces), tuple(created.values()))
