"""Детектор персон по словарю имён/фамилий и морфологии (NAME_DICT-этап).

Кандидат — два соседних слова с заглавной буквы; проверяем леммы: пара
«имя + фамилия» в любом порядке. Отдельные имена не детектим («Любовь к
природе» — не персона): это страховочный словарь, роль модели — неделя 6+.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pymorphy3

from anongw.contracts import EntityType, Span

_DATA_DIR = Path(__file__).parent / "data"


def _load(name: str) -> frozenset[str]:
    """Словарь в ё→е-нормализованном виде: леммы pymorphy отдают «черный», «дьяк»."""
    text = (_DATA_DIR / name).read_text(encoding="utf-8")
    return frozenset(
        line.strip().lower().replace("ё", "е") for line in text.splitlines() if line.strip()
    )


_FIRST_NAMES = _load("first_names.txt")
_SURNAMES = _load("surnames.txt")

_CAP_WORD_RE = re.compile(r"\b[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?\b")

_morph: pymorphy3.MorphAnalyzer | None = None


def _analyzer() -> pymorphy3.MorphAnalyzer:
    global _morph
    if _morph is None:
        _morph = pymorphy3.MorphAnalyzer()
    return _morph


@lru_cache(maxsize=4096)
def lemma(word: str) -> str:
    """Лемма слова: нижний регистр + ё→е (кэш: морфология не быстрая).

    Если среди разборов есть известный словарю вариант — берём его: pymorphy
    может выбрать омоним («Анне»→«анне», «Юлию»→«юлий» вместо «анна»/«юлия»).
    """
    parses = _analyzer().parse(word)
    if not parses:
        return word.lower().replace("ё", "е")
    for parse in parses:
        candidate = parse.normal_form.lower().replace("ё", "е")
        if candidate in _FIRST_NAMES or candidate in _SURNAMES:
            return candidate
    return parses[0].normal_form.lower().replace("ё", "е")


@lru_cache(maxsize=8192)
def lexemes(word: str) -> frozenset[str]:
    """Нормальные формы слова по всем разборам (нижний регистр, ё→е).

    Лучший разбор редкой фамилии в разных падежах попадает в разные словарные слова
    («Сведенцев» → «сведенец», «Сведенцева» → «сведенцев»; «Цэрэндоржу» → «цэрэндоржать»),
    а пересечение разборов связывает формы одной фамилии («Цэрэндорж» и «Цэрэндоржу»
    оба имеют разбор «цэрэндорж»).
    """
    return frozenset(
        parse.normal_form.lower().replace("ё", "е") for parse in _analyzer().parse(word)
    )


_PATRONYMIC_SUFFIXES = ("ович", "евич", "ьевич", "овна", "евна", "ична", "нична")


def _is_patronymic(word: str) -> bool:
    """Отчество без словаря: стандартные суффиксы («Викторович», «Павлович»)."""
    return word.lower().endswith(_PATRONYMIC_SUFFIXES)


def detect_persons(text: str) -> list[Span]:
    """Пары соседних слов с заглавной. Идём по всем парам, а не по непересекающимся
    матчам: иначе капитализованное слово перед парой («Встречайте Анну Смирнову»)
    съест вторую половину настоящей пары.

    Полное ФИО (пара + отчество) склеивается в один спан: в реальных документах
    («Кузнецов Артём Павлович») иначе отчество остаётся в тексте.
    """
    words = [(m.group(0), m.start(), m.end()) for m in _CAP_WORD_RE.finditer(text)]
    spans: list[Span] = []
    for (first, start, first_end), (second, second_start, end) in zip(
        words, words[1:], strict=False
    ):
        if second_start != first_end + 1:  # между словами ровно один пробел
            continue
        lemma_first, lemma_second = lemma(first), lemma(second)
        if (lemma_first in _FIRST_NAMES and lemma_second in _SURNAMES) or (
            lemma_first in _SURNAMES and lemma_second in _FIRST_NAMES
        ):
            # Третье слово-отчество: «Кузнецов Артём Павлович» → один спан
            next_position = _next_word(words, end)
            if next_position is not None:
                third, third_start, third_end = next_position
                if third_start == end + 1 and _is_patronymic(third):
                    spans.append(Span(start, third_end, EntityType.PERSON, text[start:third_end]))
                    continue
            spans.append(Span(start, end, EntityType.PERSON, text[start:end]))
    return spans


def _next_word(words: list[tuple[str, int, int]], after_end: int) -> tuple[str, int, int] | None:
    for word in words:
        if word[1] > after_end:
            return word
    return None
