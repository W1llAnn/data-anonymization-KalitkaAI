"""Широкий корпус русских ФИО для генерации v4.

Источники: Raven-SL/ru-pnames-list (имена, 14.6k фамилий, списки для тестирования
функций обработки имён); отчества — деривация правилами из мужских имён.
Склонение dat/acc — pymorphy3 (генерация офлайн, кэш по словам).
"""

from __future__ import annotations

import functools
import random
import re
from pathlib import Path

import pymorphy3

_CORPUS = Path(__file__).parent / "names_corpus"


def _load(name: str) -> list[str]:
    lines = (_CORPUS / name).read_text(encoding="utf-8").splitlines()
    return [
        line.strip()
        for line in lines
        if line.strip() and re.fullmatch(r"[А-ЯЁ][а-яёА-ЯЁ\-]{1,25}", line.strip())
    ]


_SURNAMES = _load("male_surnames_rus.txt")
_MALE_NAMES = _load("male_names_rus.txt")
_FEMALE_NAMES = _load("female_names_rus.txt")

_PATR_SPECIAL = {"Илья": "Ильич", "Никита": "Никитич", "Фома": "Фомич", "Лука": "Лукич"}

_morph: pymorphy3.MorphAnalyzer | None = None


def _analyzer() -> pymorphy3.MorphAnalyzer:
    global _morph
    if _morph is None:
        _morph = pymorphy3.MorphAnalyzer()
    return _morph


@functools.lru_cache(maxsize=200_000)
def _decline(word: str, case: str) -> str:
    """datv/accs с сохранением регистра; неудача — именительный."""
    try:
        for parse in _analyzer().parse(word):
            inflected = parse.inflect({case})
            if inflected:
                form = inflected[0]
                return (form[0].upper() + form[1:]) if word[0].isupper() else form
    except Exception:
        pass
    return word


def decline(word: str, case: str) -> str:
    """Падежная форма слова с сохранением регистра — для шаблонов разнообразия (v5)."""
    return _decline(word, case)


def corpus() -> tuple[list[str], list[str], list[str]]:
    """Списки корпуса: мужские фамилии, мужские имена, женские имена."""
    return _SURNAMES, _MALE_NAMES, _FEMALE_NAMES


def male_patronymic(male_name: str) -> str | None:
    if male_name in _PATR_SPECIAL:
        return _PATR_SPECIAL[male_name]
    if male_name.endswith("ь"):
        return male_name[:-1] + "евич"
    if male_name.endswith("й"):
        stem = male_name[:-1]
        return (stem[:-1] if stem[-1] in "еи" else stem) + "евич"
    if male_name.endswith(("а", "я")):
        return male_name + "ич"
    if re.search(r"[бвгджзклмнпрстфхцчшщ]$", male_name):
        return male_name.replace("ё", "е") + "ович"
    return None


def female_patronymic(male: str) -> str | None:
    if male.endswith("ович"):
        return male[:-2] + "овна"
    if male.endswith("евич"):
        return male[:-2] + "евна"
    if male.endswith("ична"):
        return male
    if male.endswith("ич"):
        return male[:-2] + "инична" if len(male) > 4 else male + "на"
    return None


def female_surname(male: str) -> str:
    lowered = male.lower()
    if lowered.endswith(("ко", "ук", "юк", "ич", "а", "я")):
        return male
    if lowered.endswith(("ий", "ый", "ой")):
        return male[:-2] + "ая"
    return male + "а"


def person_forms(rng: random.Random, full_ratio: float = 0.55) -> dict[str, str]:
    """ФИО в трёх падежах; full_ratio — доля с отчеством."""
    is_male = rng.random() < 0.5
    surname_m = rng.choice(_SURNAMES)
    with_patr = rng.random() < full_ratio

    if is_male:
        first = rng.choice(_MALE_NAMES)
        patronymic = male_patronymic(first) if with_patr else None
        surname_f = surname_m
    else:
        first = rng.choice(_FEMALE_NAMES)
        patronymic_m = male_patronymic(rng.choice(_MALE_NAMES)) if with_patr else None
        patronymic = female_patronymic(patronymic_m) if patronymic_m else None
        surname_f = female_surname(surname_m)

    nominative = " ".join(p for p in (surname_f, first, patronymic) if p)
    dative = " ".join(
        p
        for p in (
            _decline(surname_f, "datv"),
            _decline(first, "datv"),
            _decline(patronymic, "datv") if patronymic else "",
        )
        if p
    )
    accusative = " ".join(
        p
        for p in (
            _decline(surname_f, "accs"),
            _decline(first, "accs"),
            _decline(patronymic, "accs") if patronymic else "",
        )
        if p
    )
    return {"nom": nominative, "dat": dative, "acc": accusative}
