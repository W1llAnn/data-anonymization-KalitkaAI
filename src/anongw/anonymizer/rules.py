"""Rule-детекторы: строгие форматы и адреса (недели 2–3, Р2).

Строгие форматы (телефоны, email, ИНН/СНИЛС/паспорт, карты, счета) проверяются
контрольными суммами — «неоднозначные числа» остаются в тексте нетронутыми.
Адреса — канонические записи с сокращениями (г./ул./д./кв.); «рыхлые» адреса
без маркеров — работа модели (неделя 6+). Персоны — словарь в names.py.
"""

from __future__ import annotations

import re

from anongw.anonymizer.names import detect_persons
from anongw.contracts import EntityType, Span

_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+7|8)"
    r"(?:[-\s(]{0,2}\d{3}[-\s)]{0,2})"
    r"\d{3}[-\s]?\d{2}[-\s]?\d{2}(?!\d)"
)
# Хвост: (?!\w) — точка-конец предложения после адреса не мешает матчу
# («...на ivan@example.com.»), а «com.ru» жадно съедается доменной частью
# Городской телефон с кодом в скобках: (4812) 92-51-51, (495) 123-45-67
_PHONE_CITY_RE = re.compile(r"(?<!\d)\(\d{3,6}\)[\s-]*\d{2,4}[\s-]\d{2}[\s-]\d{2}(?!\d)")
_EMAIL_RE = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?!\w)")
_PASSPORT_RE = re.compile(r"(?<!\d)\d{4}\s\d{6}(?!\d)")
_SNILS_RE = re.compile(r"(?<!\d)\d{3}-\d{3}-\d{3}\s\d{2}(?!\d)")
_INN_10_RE = re.compile(r"(?<!\d)\d{10}(?!\d)")
_INN_12_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")
# Карта: 13–19 цифр слитно либо группами по 4 (16/19); валидность — алгоритм Луна.
# ОМС (16 цифр) использует совместимый алгоритм, поэтому при выделении ОМС в
# отдельный тип понадобится контекстное слово.
_CARD_PLAIN_RE = re.compile(r"(?<!\d)\d{13,19}(?!\d)")
_CARD_GROUPED_RE = re.compile(r"(?<!\d)(?:\d{4}[ -]){3}\d{4}(?:[ -]\d{3})?(?!\d)")
# Счёт: 20 цифр сами по себе неоднозначны, детектим только с контекстным словом
_ACCOUNT_RE = re.compile(r"сч[её]т\w*\s*(?:№|N|#)?\s*(\d{20})(?!\d)", re.IGNORECASE)

# Адрес: канонические сегменты с сокращениями; хотя бы город или улица.
# После «г.» только горизонтальные пробелы — иначе «2017   г.\n\nМы» даёт FP
# Сокращение начинается на границе слова — иначе «Олег Тихонов» читается
# как «…г Тихонов» (последняя буква имени сходит за «город»)
_LEFT_BOUNDARY = r"(?<![А-ЯЁа-яёA-Za-z])"
# Название с дефисом целиком: Санкт-Петербург, Ростов-на-Дону
_NAME = r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ]?[а-яё]+)*"
# Составное название целиком: «Нижний Новгород», «Старый Оскол», «Сергиев Посад».
# Второе слово с заглавной берём только после прилагательного из списка — иначе
# за название читалось бы «г. Тверь Кузнецов»
_COMPOUND_FIRST = (
    r"(?:(?:Бел|Больш|Верхн|Велик|Восточн|Горяч|Дальн|Западн|Красн|Лев|Мал|Минеральн|"
    r"Набережн|Нижн|Нов|Прав|Северн|Средн|Стар|Светл|Южн)"
    r"(?:ый|ий|ой|ая|яя|ое|ее|ые|ие)|Сергиев)"
)
_CITY_NAME = rf"(?:{_COMPOUND_FIRST}[ \t]+{_NAME}|{_NAME})"
_CITY_SEG = rf"{_LEFT_BOUNDARY}(?:г|гор(?:од)?)\.?[ \t]*{_CITY_NAME}"
_STREET_SEG = rf"{_LEFT_BOUNDARY}(?:ул|улица|пр-т|пр|проспект|пер|переулок|ш|шоссе)\.?[ \t]*{_NAME}"
_HOUSE_SEG = r"д(?:ом)?\.?\s*\d+(?:\s*(?:к|корп|стр)\.?\s*\w+)?"
_FLAT_SEG = r"кв(?:артира)?\.?\s*\d+"
_TAIL = rf"(?:[ \t]*,?[ \t]*{_HOUSE_SEG})?(?:[ \t]*,?[ \t]*{_FLAT_SEG})?"
_ADDRESS_CITY_BARE_RE = re.compile(
    rf"(?:по адресу|адрес)[ \t]+({_CITY_NAME}(?:\s*,\s*{_STREET_SEG})?{_TAIL}?)"
)
_ADDRESS_CONTEXT_RE = re.compile(
    rf"(?:по адресу|адрес[:\s])[ \t]*({_CITY_SEG}(?:\s*,\s*{_STREET_SEG})?{_TAIL})",
)
_STREET_INV_RE = re.compile(
    rf"[А-ЯЁ][а-яё-]+[ \t]+(?:ул|пр|пр-т|проспект|пер)\.?[ \t]*"
    rf"{_HOUSE_SEG}(?:[ \t]*,?[ \t]*{_FLAT_SEG})?"
)
_ADDRESS_RE = re.compile(rf"{_CITY_SEG}(?:\s*,\s*{_STREET_SEG})?{_TAIL}|{_STREET_SEG}{_TAIL}")

# Паспорт/ПТС/СТС с разделителем «№» (реальные ДКП): «8874 № 897531»,
# «01 ОО № 897531», «01 ОО № 613586». Серия 2–4 цифры (+ до 2 букв) обязательна,
# иначе «заказ №123456» ложно срабатывает
# Паспорт/ПТС/СТС с двухчастной серией и префиксом: «66 02 №670101», «серия ТС 67 №836488»
# (ТС — часть обозначения серии на документе). Буквы перед серией — только когда они
# есть: группа из одних пробелов захватывала пробел перед номером, и спан начинался
# с него. Слово-тип документа («ПТС 43 АА № 654321») в спан не входит: буквы не
# начинаются внутри слова и не называют тип документа
_DOC_TYPE_WORD = r"(?:ППТС|ПТС|СТС|ВУ)"
_PASSPORT_NO2_RE = re.compile(
    r"(?<!\d)(?:"
    rf"{_LEFT_BOUNDARY}(?!{_DOC_TYPE_WORD}\b)[А-ЯЁ]{{1,3}}[ \t-]*)?"
    r"\d{1,4}(?:[ \t-]*\d{2})?[ \t-]*"
    r"[А-ЯЁ]{0,3}[ \t-]*№\s*\d{6,7}(?!\d)"
)
_PASSPORT_NO_RE = re.compile(r"(?<!\d)\d{1,4}[ \t-]*[А-ЯЁ]{0,2}[ \t-]*№\s*\d{6}(?!\d)")


def _digits(value: str) -> list[int]:
    return [int(ch) for ch in value if ch.isdigit()]


def _luhn_valid(digits: list[int]) -> bool:
    total = 0
    for position, digit in enumerate(reversed(digits)):
        if position % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _inn10_valid(digits: list[int]) -> bool:
    weights = (2, 4, 10, 3, 5, 9, 4, 6, 8)
    control = sum(d * w for d, w in zip(digits[:9], weights, strict=True)) % 11 % 10
    return control == digits[9]


def _inn12_valid(digits: list[int]) -> bool:
    weights1 = (7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
    weights2 = (3, 7, 2, 4, 10, 3, 5, 9, 4, 6, 8)
    control1 = sum(d * w for d, w in zip(digits[:10], weights1, strict=True)) % 11 % 10
    if control1 != digits[10]:
        return False
    control2 = sum(d * w for d, w in zip(digits[:11], weights2, strict=True)) % 11 % 10
    return control2 == digits[11]


def _snils_valid(digits: list[int]) -> bool:
    control = sum(d * (9 - i) for i, d in enumerate(digits[:9])) % 101
    if control == 100:
        control = 0
    return control == digits[9] * 10 + digits[10]


def _is_hotline(value: str) -> bool:
    """Федеральный номер 8-800 — горячая линия, публичный, не персональный телефон.

    Код идёт сразу за «8»/«+7»; в записи с кодом в скобках — «(800) 123-45-67» — он первый.
    """
    digits = _digits(value)
    with_trunk = len(digits) == 11 and value.lstrip("+").startswith(("7", "8"))
    code = digits[1:4] if with_trunk else digits[:3]
    return code == [8, 0, 0]


def _spans(
    text: str, pattern: re.Pattern[str], entity_type: EntityType, group: int = 0
) -> list[Span]:
    return [
        Span(match.start(group), match.end(group), entity_type, match.group(group))
        for match in pattern.finditer(text)
    ]


def _resolve_overlaps(text: str, spans: list[Span]) -> list[Span]:
    """Пересекающиеся спаны одного типа объединяются в союз (min start, max end):
    терять ни один фрагмент ПДн нельзя, а «оставить более длинный» рвал хвосты
    (адрес контекста «Москва, ул. Тверская д. 1» + улица с квартирой «… кв. 5»).
    Разные типы не смешиваются — смешение уже отсечено приоритетами выше."""
    accepted: list[Span] = []
    for span in sorted(spans, key=lambda s: (s.start, -s.end)):
        if accepted and span.start < accepted[-1].end:
            previous = accepted[-1]
            if span.entity_type == previous.entity_type:
                # Один тип — союз (min start, max end): не терять фрагменты ПДн
                union_start = min(previous.start, span.start)
                union_end = max(previous.end, span.end)
                accepted[-1] = Span(
                    union_start, union_end, previous.entity_type, text[union_start:union_end]
                )
            # Разные типы: остаётся более длинный (email поверх «телефона» внутри)
            elif len(span.text) > len(previous.text):
                accepted[-1] = span
            continue
        accepted.append(span)
    return accepted


def detect_strict(text: str) -> list[Span]:
    """Все находки строгих форматов, без пересечений, слева направо."""
    found: list[Span] = []

    found += _spans(text, _EMAIL_RE, EntityType.EMAIL)
    for span in _spans(text, _SNILS_RE, EntityType.DOC_ID):
        if _snils_valid(_digits(span.text)):
            found.append(span)
    found += _spans(text, _PASSPORT_RE, EntityType.DOC_ID)
    found += _spans(text, _PASSPORT_NO_RE, EntityType.DOC_ID)  # «8874 № 897531», «01 ОО № 897531»
    found += _spans(
        text, _PASSPORT_NO2_RE, EntityType.DOC_ID
    )  # «66 02 №670101», «серия ТС 67 №836488»

    for span in _spans(text, _INN_12_RE, EntityType.DOC_ID):
        if _inn12_valid(_digits(span.text)):
            found.append(span)
    for span in _spans(text, _INN_10_RE, EntityType.DOC_ID):
        if _inn10_valid(_digits(span.text)):
            found.append(span)

    for span in _spans(text, _CARD_PLAIN_RE, EntityType.DOC_ID):
        if _luhn_valid(_digits(span.text)):
            found.append(span)
    for span in _spans(text, _CARD_GROUPED_RE, EntityType.DOC_ID):
        if _luhn_valid(_digits(span.text)):
            found.append(span)
    for match in _ACCOUNT_RE.finditer(text):
        start, end = match.span(1)  # ПДн — только номер, слово «счёт» остаётся в тексте
        found.append(Span(start, end, EntityType.DOC_ID, match.group(1)))

    # Горячая линия 8-800 — не персональные данные, в датасете такие ловушки не размечаются
    found += [
        span for span in _spans(text, _PHONE_RE, EntityType.PHONE) if not _is_hotline(span.text)
    ]
    found += [
        span
        for span in _spans(text, _PHONE_CITY_RE, EntityType.PHONE)  # городские с кодом в скобках
        if not _is_hotline(span.text)
    ]

    return _resolve_overlaps(text, found)


def detect_addresses(text: str) -> list[Span]:
    """Только адресные паттерны (без словаря персон) — для гибрида."""
    spans = (
        _spans(text, _ADDRESS_RE, EntityType.ADDRESS)
        + _spans(text, _ADDRESS_CONTEXT_RE, EntityType.ADDRESS, group=1)
        + _spans(text, _ADDRESS_CITY_BARE_RE, EntityType.ADDRESS, group=1)
        + _spans(text, _STREET_INV_RE, EntityType.ADDRESS)
    )
    merged = _resolve_overlaps(text, spans)
    return [Span(s.start, s.end, s.entity_type, text[s.start : s.end]) for s in merged]


def detect(text: str) -> list[Span]:
    """Полный rule-конвейер: строгие форматы + адреса + персоны (словарь).

    ВНИМАНИЕ: словарная детекция персон — fallback без модели (CI/офлайн);
    в проде персоны определяет обученная модель (HybridAnonymizer).
    """
    found = detect_strict(text)
    found += _spans(text, _ADDRESS_RE, EntityType.ADDRESS)
    found += _spans(text, _ADDRESS_CONTEXT_RE, EntityType.ADDRESS, group=1)
    found += _spans(text, _ADDRESS_CITY_BARE_RE, EntityType.ADDRESS, group=1)
    found += _spans(text, _STREET_INV_RE, EntityType.ADDRESS)
    found += detect_persons(text)
    return _resolve_overlaps(text, found)
