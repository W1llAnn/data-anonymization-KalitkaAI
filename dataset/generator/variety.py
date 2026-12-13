"""Шаблоны разнообразия (v5) — обучающие.

train_v4 учит модель тринадцати шаблонам, и в них нет того, на чём споткнулся контроль:
обращение «Уважаемый + имя» (модель приклеивала слово обращения к персоне), по одной
записи телефона, почты и адреса, имя только в двух падежах, ни одного чистого текста.
Здесь — понятия в нескольких разных обрамлениях: один шаблон на понятие учит модели
не понятие, а примету шаблона (реплика «— Имя» → «— пожалуйста» тоже персона).

Политика разметки как в train_v4: персона — любое упоминание человека (ФИО, фамилия,
имя, инициалы с фамилией); телефон и почта — любые; адрес — «город, улица, дом…»;
документ — паспорт, ИНН, СНИЛС, карта, расчётный счёт. Ловушки не размечаются:
номера заказов и договоров, суммы, даты, БИК и корреспондентский счёт банка, горячие
линии 8-800, логины, артикулы и трек-коды. Контрольные шаблоны — в holdouts.py.
"""

from __future__ import annotations

import datetime
import random

from dataset.generator.names_wide import (
    corpus,
    decline,
    female_patronymic,
    female_surname,
    male_patronymic,
)
from dataset.generator.pii_gen import (
    generate_account,
    generate_card,
    generate_inn10,
    generate_inn12,
    generate_snils,
)
from dataset.generator.pools import CITIES, STREETS
from dataset.generator.render import Slot, render_parts
from dataset.generator.templates import Example

# Подписи полей в реальных документах пишут по-разному. Одна подпись на поле в обучении
# заставила модель пропускать значение после незнакомой подписи («Сотовый: …»)
_LABELS = {
    "phone": ("Телефон", "Тел.", "Сотовый", "Моб.", "Мобильный", "Контактный телефон"),
    "email": ("Электронная почта", "E-mail", "Почта", "Эл. адрес", "Адрес электронной почты"),
    "address": (
        "Адрес",
        "Адрес регистрации",
        "Место жительства",
        "Домашний адрес",
        "Адрес фактического проживания",
    ),
    "passport": (
        "Паспорт",
        "Паспорт гражданина РФ",
        "Паспортные данные",
        "Документ, удостоверяющий личность: паспорт",
    ),
}


def label(rng: random.Random, kind: str) -> str:
    """Подпись поля — случайная из привычных вариантов."""
    return rng.choice(_LABELS[kind])


# Почты в бытовом разнообразии: домены и локальные части, как в реальной переписке
_DOMAINS = (
    "mail.ru",
    "yandex.ru",
    "bk.ru",
    "list.ru",
    "gmail.com",
    "rambler.ru",
    "internet.ru",
)
_LOCALS = (
    "i.ivanov",
    "ivanov.i",
    "e.petrova",
    "petrova_elena",
    "s.sidorov",
    "o.kuznetsova",
    "a.smirnov85",
    "n.fomina",
    "work.kozlov",
    "m.orlova",
    "d.lebedev",
    "v.gromova",
    "olga.nikitina",
    "sergey.volkov",
)

_STREET_KINDS = (
    "ул.",
    "ул",
    "улица",
    "пр-т",
    "проспект",
    "пер.",
    "переулок",
    "ш.",
    "шоссе",
    "бульвар",
)

# Реквизиты банка в счета́х-ловушках: БИК (9 цифр) и корреспондентский счёт (20 цифр) —
# не персональные данные; в тексте они идут без слова «счёт» перед номером
BIK = "044525225"
CORR = "30101810400000000225"

# Обращения парами «мужское / женское»
_SALUTATIONS = (
    ("Уважаемый", "Уважаемая"),
    ("Глубокоуважаемый", "Глубокоуважаемая"),
    ("Дорогой", "Дорогая"),
)


class Person:
    """Человек из широкого корпуса: пол, части ФИО и падежные формы.

    full_nom / full_dat / full_acc / full_gen — ФИО целиком (фамилия первой, как в train_v4);
    surname_nom и first_nom — по одному слову.
    """

    def __init__(
        self,
        gender: str,
        first: str,
        surname: str,
        patronymic: str,
        full_dat: str,
        full_acc: str,
        full_gen: str,
    ) -> None:
        self.gender = gender
        self.first = first
        self.surname = surname
        self.patronymic = patronymic
        self.full_dat = full_dat
        self.full_acc = full_acc
        self.full_gen = full_gen

    @property
    def full_nom(self) -> str:
        return " ".join(part for part in (self.surname, self.first, self.patronymic) if part)

    @property
    def surname_nom(self) -> str:
        return self.surname

    @property
    def first_nom(self) -> str:
        return self.first

    @property
    def first_dat(self) -> str:
        return decline(self.first, "datv")

    @property
    def reversed_nom(self) -> str:
        """«Имя Отчество Фамилия» — как в заявлениях."""
        return " ".join(part for part in (self.first, self.patronymic, self.surname) if part)

    @property
    def initials_nom(self) -> str:
        """«И. О. Фамилия» — подпись."""
        initials = f"{self.first[0]}."
        if self.patronymic:
            initials += f" {self.patronymic[0]}."
        return f"{initials} {self.surname}"

    @property
    def named_patronymic(self) -> str:
        """«Имя Отчество» — обращение."""
        return " ".join(part for part in (self.first, self.patronymic) if part)


def _make_person(rng: random.Random, is_male: bool, surname: str, with_patronymic: bool) -> Person:
    surnames, male_names, female_names = corpus()
    if is_male:
        first = rng.choice(male_names)
        patronymic = (male_patronymic(first) or "") if with_patronymic else ""
    else:
        first = rng.choice(female_names)
        father = male_patronymic(rng.choice(male_names)) if with_patronymic else None
        patronymic = (female_patronymic(father) or "") if father else ""
        surname = female_surname(surname)

    def joined(tag: str) -> str:
        return " ".join(
            part
            for part in (
                decline(surname, tag),
                decline(first, tag),
                decline(patronymic, tag) if patronymic else "",
            )
            if part
        )

    return Person(
        "m" if is_male else "f",
        first,
        surname,
        patronymic,
        full_dat=joined("datv"),
        full_acc=joined("accs"),
        full_gen=joined("gent"),
    )


def person(rng: random.Random, with_patronymic: bool = False) -> Person:
    """ФИО в пяти падежах. with_patronymic — отчество обязательно (для обращений):
    у отдельных имён оно правилами не выводится — тогда берём другое имя."""
    surnames, _, _ = corpus()
    is_male = rng.random() < 0.5
    surname = rng.choice(surnames)
    keep = with_patronymic or rng.random() < 0.5
    who = _make_person(rng, is_male, surname, keep)
    while keep and not who.patronymic:
        who = _make_person(rng, is_male, surname, True)
    return who


def salutation(rng: random.Random, who: Person) -> str:
    """Слово обращения по полу: «Уважаемый» / «Уважаемая» …"""
    return rng.choice(_SALUTATIONS)[who.gender == "f"]


def _date(rng: random.Random) -> str:
    return f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.2026"


def _dates(rng: random.Random, count: int) -> list[str]:
    """Различные даты 2026 года по возрастанию — там, где важен порядок (заявка → ответ)."""
    first = datetime.date(2026, 1, 1)
    return [
        (first + datetime.timedelta(days=day)).strftime("%d.%m.%Y")
        for day in sorted(rng.sample(range(365), count))
    ]


def _birth_date(rng: random.Random) -> str:
    """Дата рождения взрослого человека: год не из текущего."""
    return f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(1960, 2004)}"


def _money(rng: random.Random) -> str:
    return f"{rng.randint(10, 900)} {rng.randint(0, 999):03d}"


def _sum(value: int) -> str:
    """Сумма с разрядами: 727 408."""
    return f"{value:,}".replace(",", " ")


def _phone(rng: random.Random) -> str:
    """Мобильный номер в одной из бытовых записей."""
    code, body = f"9{rng.randint(10, 99)}", f"{rng.randint(100, 999)}"
    pair = f"{rng.randint(10, 99)}-{rng.randint(10, 99)}"
    return rng.choice(
        (
            f"+7 {code} {body}-{pair}",
            f"8 {code} {body}-{pair}",
            f"8 ({code}) {body}-{pair}",
            f"+7 ({code}) {body}-{pair}",
            f"8-{code}-{body}-{pair}",
            f"+7 {code} {body} {pair.replace('-', ' ')}",
            f"8{code}{body}{pair.replace('-', '')}",
            f"+7{code}{body}{pair.replace('-', '')}",
        )
    )


def _hotline(rng: random.Random) -> str:
    """Горячая линия 8-800 в одной из записей — ловушка, не персональный номер."""
    number = f"{rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(10, 99)}"
    return rng.choice(
        (f"8-800-{number}", f"8 800 {number}", f"8 (800) {number}", f"+7 800 {number}")
    )


def _email(rng: random.Random) -> str:
    return f"{rng.choice(_LOCALS)}@{rng.choice(_DOMAINS)}"


def _address(rng: random.Random) -> str:
    """Адрес в одной из бытовых записей: с «г.» и без, разные типы улицы и корпуса."""
    house = rng.choice(("д.", "дом", ""))
    street = f"{rng.choice(_STREET_KINDS)} {rng.choice(STREETS)}, {house} {rng.randint(1, 120)}"
    parts = [f"{rng.choice(('г. ', ''))}{rng.choice(CITIES)}, {' '.join(street.split())}"]
    roll = rng.random()
    if roll < 0.25:
        parts.append(f"кв. {rng.randint(1, 300)}")
    elif roll < 0.4:
        parts.append(f"корп. {rng.randint(1, 5)}")
    elif roll < 0.5:
        parts.append(f"оф. {rng.randint(10, 400)}")
    return ", ".join(parts)


def _city_case(city: str, tag: str) -> str:
    """Город в падеже: склоняется последнее слово («Санкт-Петербург» → «Санкт-Петербурга»)."""
    head, separator, tail = city.rpartition("-")
    return f"{head}{separator}{decline(tail, tag)}" if separator else decline(city, tag)


def _passport(rng: random.Random) -> str:
    """Паспорт: серия и номер через пробел или с «№», серия четырьмя или двумя+двумя цифрами."""
    series, number = f"{rng.randint(1000, 9999)}", f"{rng.randint(100000, 999999)}"
    return rng.choice(
        (f"{series} № {number}", f"{series} {number}", f"{series[:2]} {series[2:]} № {number}")
    )


def _inn(rng: random.Random) -> str:
    return generate_inn10(rng) if rng.random() < 0.6 else generate_inn12(rng)


def _card(rng: random.Random) -> str:
    return generate_card(rng, grouped=rng.random() < 0.7)


def _tracking(rng: random.Random) -> str:
    """Трек-код почтового отправления — ловушка, не документ."""
    return f"{rng.choice(('RD', 'RA', 'RJ'))}{rng.randint(100000000, 999999999)}RU"


def _article(rng: random.Random) -> str:
    """Артикул: четыре группы цифр (похож на телефон без кода страны), «АРТ-…» или «0000-000»."""
    if rng.random() < 0.4:
        head = f"{rng.randint(100, 999)}-{rng.randint(100, 999)}"
        return f"{head}-{rng.randint(10, 99)}-{rng.randint(10, 99)}"
    if rng.random() < 0.5:
        return f"АРТ-{rng.randint(100000, 999999)}"
    return f"{rng.randint(1000, 9999)}-{rng.randint(100, 999)}"


# --- Письма ---


def build_letter_salutation(rng: random.Random, index: int) -> Example:
    """Официальный ответ с обращением к человеку: слово обращения вне спана.

    Обращение стоит в начале текста или под шапкой; имя — в любой форме, в том числе
    в косвенном падеже (в реальных письмах так тоже пишут)."""
    who = person(rng, with_patronymic=True)
    addressee = rng.choice((who.reversed_nom, who.named_patronymic, who.initials_nom, who.full_dat))
    header = f"Уведомление № {rng.randint(1000, 99999)}\n" if rng.random() < 0.4 else ""
    request, deadline = _dates(rng, 2)
    parts: list[str | Slot] = [
        header,
        f"{salutation(rng, who)} ",
        Slot("PERSON", addressee, "e1"),
        "!\n\n",
        f"В ответ на обращение от {request} № {rng.randint(1000, 99999)} сообщаем: "
        "запрос принят к рассмотрению. ",
        f"Срок подготовки ответа — до {deadline}.\n\n",
        "По возникающим вопросам звоните по телефону ",
        Slot("PHONE", _phone(rng), "e2"),
        " или пишите на ",
        Slot("EMAIL", _email(rng), "e3"),
        ".\n\nС уважением,\nотдел работы с обращениями",
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "letter", "letter_salutation", text, tuple(spans))


def build_letter_memo(rng: random.Random, index: int) -> Example:
    """Служебная записка с шапкой «Кому / Копия / От»: три человека, адресат в винительном."""
    to, copy, author = person(rng), person(rng), person(rng)
    parts: list[str | Slot] = [
        "Кому: ",
        Slot("PERSON", to.full_nom, "e1"),
        "\nКопия: ",
        Slot("PERSON", copy.full_nom, "e2"),
        "\nОт: ",
        Slot("PERSON", author.full_nom, "e3"),
        f"\nДата: {_date(rng)}\n",
        f"Тема: график отгрузок на {rng.choice(('январь', 'февраль', 'март'))}\n\n",
        "Прошу ",
        Slot("PERSON", to.full_acc, "e1"),
        " согласовать график до конца недели. Вопросы — по телефону ",
        Slot("PHONE", _phone(rng), "e4"),
        " или по адресу ",
        Slot("EMAIL", _email(rng), "e5"),
        ".",
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "letter", "letter_memo", text, tuple(spans))


def build_letter_dear(rng: random.Random, index: int) -> Example:
    """Неформальное письмо: обращение по имени, подпись ФИО, почта и телефон."""
    friend, author = person(rng), person(rng)
    greeting = rng.choice(("Привет, ", "Здравствуй, "))
    parts: list[str | Slot] = [
        greeting,
        Slot("PERSON", friend.first_nom, "e1"),
        f"!\n\nСпасибо за встречу {_date(rng)}. Фотографии с поездки высылаю на почту ",
        Slot("EMAIL", _email(rng), "e2"),
        ". Если письмо не придёт, позвони мне: ",
        Slot("PHONE", _phone(rng), "e3"),
        ".\n\nОбнимаю,\n",
        Slot("PERSON", author.full_nom, "e4"),
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "letter", "letter_dear", text, tuple(spans))


def build_letter_refund(rng: random.Random, index: int) -> Example:
    """Ответ на претензию: сумма и даты — ловушки, карта и контакты — персональные данные."""
    who = person(rng)
    parts: list[str | Slot] = [
        "Здравствуйте, ",
        Slot("PERSON", who.full_dat, "e1"),
        f"!\n\nПо претензии № {rng.randint(10000, 99999)} от {_date(rng)} сообщаем: "
        "возврат средств "
        f"в размере {_money(rng)} руб. будет выполнен на карту ",
        Slot("DOC_ID", _card(rng), "e2"),
        " в течение 10 рабочих дней.\n\nУточнить статус можно по телефону ",
        Slot("PHONE", _phone(rng), "e3"),
        " или по почте ",
        Slot("EMAIL", _email(rng), "e4"),
        ".",
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "letter", "letter_refund", text, tuple(spans))


def build_letter_claim(rng: random.Random, index: int) -> Example:
    """Обращение гражданина: заявитель, паспорт, адрес; номер лицевого счёта — ловушка."""
    who = person(rng)
    parts: list[str | Slot] = [
        f"Обращение от {_date(rng)}\n\nПрошу разобраться с начислениями по лицевому счёту "
        f"{rng.randint(10000000, 99999999)}. Заявитель: ",
        Slot("PERSON", who.reversed_nom, "e1"),
        ", паспорт ",
        Slot("DOC_ID", _passport(rng), "e2"),
        ", адрес: ",
        Slot("ADDRESS", _address(rng), "e3"),
        ".\n\nОтвет прошу направить на ",
        Slot("EMAIL", _email(rng), "e4"),
        " или сообщить по телефону ",
        Slot("PHONE", _phone(rng), "e5"),
        f".\n\nДата: {_date(rng)}",
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "letter", "letter_claim", text, tuple(spans))


# --- Документы ---


def build_document_order(rng: random.Random, index: int) -> Example:
    """Приказ: одно лицо в винительном и родительном, дата и номер — ловушки."""
    who = person(rng)
    application, appointment = _dates(rng, 2)
    parts: list[str | Slot] = [
        f"ПРИКАЗ № {rng.randint(100, 999)}\n\nНазначить ",
        Slot("PERSON", who.full_acc, "e1"),
        f" ответственным за приёмку товара с {appointment}.\nОснование: заявление ",
        Slot("PERSON", who.full_gen, "e1"),
        f" от {application}.\n\nКонтакт отдела кадров: ",
        Slot("EMAIL", _email(rng), "e2"),
        ", тел. ",
        Slot("PHONE", _phone(rng), "e3"),
        ".",
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "document", "document_order", text, tuple(spans))


def build_document_card(rng: random.Random, index: int) -> Example:
    """Личная карточка: все пять типов в одном документе, дата рождения — ловушка."""
    who = person(rng)
    parts: list[str | Slot] = [
        "ЛИЧНАЯ КАРТОЧКА\n\nФИО: ",
        Slot("PERSON", who.reversed_nom, "e1"),
        f"\nДата рождения: {_birth_date(rng)}\n{label(rng, 'passport')}: ",
        Slot("DOC_ID", _passport(rng), "e2"),
        "\nИНН: ",
        Slot("DOC_ID", _inn(rng), "e3"),
        "\nСНИЛС: ",
        Slot("DOC_ID", generate_snils(rng), "e4"),
        f"\n{label(rng, 'address')}: ",
        Slot("ADDRESS", _address(rng), "e5"),
        f"\n{label(rng, 'phone')}: ",
        Slot("PHONE", _phone(rng), "e6"),
        f"\n{label(rng, 'email')}: ",
        Slot("EMAIL", _email(rng), "e7"),
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "document", "document_card", text, tuple(spans))


def build_document_statement(rng: random.Random, index: int) -> Example:
    """Заявление: ФИО, паспорт, адрес, контакты, подпись инициалами; номер обращения — ловушка."""
    who = person(rng)
    parts: list[str | Slot] = [
        "ЗАЯВЛЕНИЕ\n\nЯ, ",
        Slot("PERSON", who.reversed_nom, "e1"),
        f", дата рождения {_date(rng)}, документ, удостоверяющий личность: паспорт ",
        Slot("DOC_ID", _passport(rng), "e2"),
        ", зарегистрирован(а) по адресу: ",
        Slot("ADDRESS", _address(rng), "e3"),
        f".\n\nПрошу рассмотреть обращение № {rng.randint(100000, 999999)}. Ответ направить на ",
        Slot("EMAIL", _email(rng), "e4"),
        " или сообщить по телефону ",
        Slot("PHONE", _phone(rng), "e5"),
        f".\n\nДата: {_date(rng)}\nПодпись: ",
        Slot("PERSON", who.initials_nom, "e1"),
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "document", "document_statement", text, tuple(spans))


def build_document_proxy(rng: random.Random, index: int) -> Example:
    """Доверенность: двое, адрес перед запятой, подпись инициалами; номер и дата — ловушки."""
    who, other = person(rng), person(rng)
    parts: list[str | Slot] = [
        f"ДОВЕРЕННОСТЬ № {rng.randint(100, 999)}\n\nЯ, ",
        Slot("PERSON", who.reversed_nom, "e1"),
        ", документ, удостоверяющий личность: паспорт ",
        Slot("DOC_ID", _passport(rng), "e2"),
        ", зарегистрирован(а) по адресу: ",
        Slot("ADDRESS", _address(rng), "e3"),
        ",\nнастоящей доверяю ",
        Slot("PERSON", other.full_dat, "e4"),
        " (паспорт ",
        Slot("DOC_ID", _passport(rng), "e5"),
        f") получить корреспонденцию и документы.\n\nДата: {_date(rng)}\nПодпись: ",
        Slot("PERSON", who.initials_nom, "e1"),
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "document", "document_proxy", text, tuple(spans))


def build_document_resume(rng: random.Random, index: int) -> Example:
    """Анкета соискателя: все пять типов, стаж и дата рождения — ловушки."""
    who = person(rng)
    parts: list[str | Slot] = [
        "АНКЕТА СОИСКАТЕЛЯ\n\nФамилия, имя, отчество: ",
        Slot("PERSON", who.reversed_nom, "e1"),
        f"\nДата рождения: {_birth_date(rng)}\n{label(rng, 'address')}: ",
        Slot("ADDRESS", _address(rng), "e2"),
        f"\n{label(rng, 'phone')}: ",
        Slot("PHONE", _phone(rng), "e3"),
        f"\n{label(rng, 'email')}: ",
        Slot("EMAIL", _email(rng), "e4"),
        f"\n{label(rng, 'passport')} (для оформления пропуска): ",
        Slot("DOC_ID", _passport(rng), "e5"),
        f"\n\nСтаж работы: {rng.randint(1, 20)} лет. Подпись: ",
        Slot("PERSON", who.initials_nom, "e1"),
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "document", "document_resume", text, tuple(spans))


# --- Интервью и диалоги ---


def build_interview_surname(rng: random.Random, index: int) -> Example:
    """Диалог: реплики по фамилии и по имени, рядом реплики без имён; адрес редакции."""
    guest = person(rng)
    parts: list[str | Slot] = [
        "— Представьтесь, пожалуйста.\n— ",
        Slot("PERSON", guest.surname_nom, "e1"),
        ", работаю инженером.\n\n— ",
        Slot("PERSON", guest.first_nom, "e1"),
        ", где вас искать читателям?\n— Пишите на ",
        Slot("EMAIL", _email(rng), "e2"),
        ", звоните ",
        Slot("PHONE", _phone(rng), "e3"),
        ".\n\n— Спасибо за ответы!\n\nБеседовал корреспондент. Адрес редакции: ",
        Slot("ADDRESS", _address(rng), "e4"),
        ".",
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "interview", "interview_surname", text, tuple(spans))


def build_interview_moving(rng: random.Random, index: int) -> Example:
    """Интервью о переезде: город в родительном падеже, адрес, паспорт и ИНН."""
    guest = person(rng)
    parts: list[str | Slot] = [
        "Интервью: ",
        Slot("PERSON", guest.full_nom, "e1"),
        " о переезде\n\n— Откуда вы родом?\n— Из ",
        Slot("ADDRESS", f"г. {_city_case(rng.choice(CITIES), 'gent')}", "e2"),
        ".\n— Где живёте сейчас?\n— ",
        Slot("ADDRESS", _address(rng), "e3"),
        ".\n— Документы для конкурса отправляли?\n— Да, копию паспорта ",
        Slot("DOC_ID", _passport(rng), "e4"),
        " и ИНН ",
        Slot("DOC_ID", _inn(rng), "e5"),
        ".\n— Телефон для связи: ",
        Slot("PHONE", _phone(rng), "e6"),
        ".",
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "interview", "interview_moving", text, tuple(spans))


def build_interview_named(rng: random.Random, index: int) -> Example:
    """Короткое представление в диалоге: «Меня зовут …», адрес, карта для гонорара."""
    guest = person(rng)
    parts: list[str | Slot] = [
        "Разговор с гостем\n\n— Как вас зовут?\n— Меня зовут ",
        Slot("PERSON", guest.full_nom, "e1"),
        ".\n— Где вы живёте?\n— ",
        Slot("ADDRESS", _address(rng), "e2"),
        ".\n— Гонорар перевести на карту?\n— Да, на ",
        Slot("DOC_ID", _card(rng), "e3"),
        f".\n— {label(rng, 'phone')}: ",
        Slot("PHONE", _phone(rng), "e4"),
        f", {label(rng, 'email').lower()} ",
        Slot("EMAIL", _email(rng), "e5"),
        ".\n\nЗаписано со слов гостя.",
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "interview", "interview_named", text, tuple(spans))


# --- Договор ---


def build_contract_service(rng: random.Random, index: int) -> Example:
    """Договор оказания услуг: стороны с документами, счёт с контекстом; БИК — ловушка."""
    executor, customer = person(rng), person(rng)
    sides: list[str | Slot] = []
    for number, side in enumerate((executor, customer), start=1):
        base = number * 10
        sides += [
            "Исполнитель: " if number == 1 else "Заказчик: ",
            Slot("PERSON", side.reversed_nom, f"e{base + 1}"),
            ", паспорт ",
            Slot("DOC_ID", _passport(rng), f"e{base + 2}"),
            ", ИНН ",
            Slot("DOC_ID", _inn(rng), f"e{base + 3}"),
            ", адрес: ",
            Slot("ADDRESS", _address(rng), f"e{base + 4}"),
            ",\nтел. ",
            Slot("PHONE", _phone(rng), f"e{base + 5}"),
            ", e-mail: ",
            Slot("EMAIL", _email(rng), f"e{base + 6}"),
            ".\n",
        ]
    parts: list[str | Slot] = [f"ДОГОВОР № {rng.randint(100, 999)} оказания услуг\n\n", *sides]
    parts += [
        f"\nСтоимость услуг: {_money(rng)} руб. Расчётный счёт ",
        Slot("DOC_ID", generate_account(rng), "e30"),
        f" в АО «Городской банк», БИК {BIK}, к/с {CORR}.\n\n",
        f"Акт № {rng.randint(100, 999)} подписан {_date(rng)}.",
    ]
    text, spans = render_parts(parts)
    return Example(f"var_{index:04d}", "contract", "contract_service", text, tuple(spans))


# --- Обучающие тексты без персональных данных ---


def build_clean_invoice(rng: random.Random, index: int) -> Example:
    """Счёт на оплату между организациями: реквизиты банка, суммы и НДС — ловушки."""
    total = rng.randint(10000, 900000)
    vat = round(total * 20 / 120)  # НДС внутри суммы: 20 % от 120 %
    text = (
        f"Счёт № {rng.randint(1000, 9999)} от {_date(rng)}\n\n"
        "Поставщик: ООО «Вектор». Покупатель: АО «Гарант».\n"
        f"Услуга: доставка оборудования. Количество: {rng.randint(2, 40)} ед.\n"
        f"Итого к оплате: {_sum(total)} руб., в том числе НДС 20 % — {_sum(vat)} руб.\n"
        f"Оплата — в течение 5 рабочих дней по реквизитам: БИК {BIK}, к/с {CORR}.\n"
    )
    return Example(f"var_{index:04d}", "letter", "clean_invoice", text, ())


def build_clean_support(rng: random.Random, index: int) -> Example:
    """Страница поддержки: горячая линия 8-800, логин, время и номер обращения."""
    login = rng.randint(10000, 99999)
    text = (
        "Служба поддержки работает ежедневно с 09:00 до 21:00 по московскому времени.\n"
        f"Горячая линия: {_hotline(rng)} (звонок бесплатный). "
        f"Телефон для юрлиц: {_hotline(rng)}.\n"
        f"Личный кабинет: cabinet.company-shop.ru, логин для входа — client{login}.\n"
        f"Номер обращения: REQ-{rng.randint(100000, 999999)}; среднее время ответа — "
        f"{rng.randint(5, 20)} минут."
    )
    return Example(f"var_{index:04d}", "letter", "clean_support", text, ())


def build_clean_protocol(rng: random.Random, index: int) -> Example:
    """Протокол совещания: даты, суммы и кабинет — неоднозначные числа."""
    meeting, report_due, next_meeting = _dates(rng, 3)
    text = (
        f"Протокол совещания от {meeting}\n\n"
        f"Присутствовали: {rng.randint(5, 12)} человек. Повестка: план поставок, сроки, бюджет.\n"
        f"Бюджет направления — {_money(rng)} руб.; промежуточный отчёт — до {report_due}.\n"
        f"Ответственный — отдел логистики, кабинет {rng.randint(10, 450)}. Следующее совещание — "
        f"{next_meeting} в {rng.randint(10, 18)}:30."
    )
    return Example(f"var_{index:04d}", "document", "clean_protocol", text, ())


def build_clean_price(rng: random.Random, index: int) -> Example:
    """Прайс: артикулы, похожие на номера телефонов, трек-код и суммы."""
    rows = []
    for _ in range(rng.randint(3, 6)):
        article = _article(rng)
        count, price = rng.randint(1, 50), rng.randint(100, 9000)
        rows.append(f"{article}: {count} шт. × {price} руб. = {_sum(count * price)} руб.")
    text = f"Прайс-лист от {_date(rng)}\n\n" + "\n".join(rows) + f"\n\nТрек-код: {_tracking(rng)}."
    return Example(f"var_{index:04d}", "document", "clean_price", text, ())


def build_clean_parcel_status(rng: random.Random, index: int) -> Example:
    """Статус посылки: трек-номер в другой огласовке, срок хранения и вес."""
    sent, delivery = _dates(rng, 2)
    text = (
        "Статус отправления\n\n"
        f"Посылка передана в сортировочный центр {sent}. Трек-номер: {_tracking(rng)}.\n"
        f"Ожидаемая доставка — {delivery}. Срок хранения в пункте выдачи — "
        f"{rng.randint(3, 14)} дней, вес — {rng.randint(1, 9)},{rng.randint(0, 9)} кг."
    )
    return Example(f"var_{index:04d}", "letter", "clean_parcel_status", text, ())


def build_clean_dialogue(rng: random.Random, index: int) -> Example:
    """Интервью без имён: реплики «— Спасибо», «— Пожалуйста» — не персоны."""
    text = (
        "— Расскажите, как вы пришли в профессию?\n"
        f"— Случайно: пришёл на практику в 20{rng.randint(10, 20)} году и остался.\n\n"
        "— Что для вас главное в работе?\n"
        "— Порядок в документах. Мы обрабатываем около "
        f"{rng.randint(100, 900)} заказов в месяц.\n\n"
        "— Спасибо за ответы!\n— Пожалуйста. Если понадобятся уточнения, пишите в отдел по работе "
        f"с клиентами, кабинет {rng.randint(10, 300)}."
    )
    return Example(f"var_{index:04d}", "interview", "clean_dialogue", text, ())


def build_clean_news(rng: random.Random, index: int) -> Example:
    """Новость: город без адреса, числа, суммы; справочная служба — горячая линия."""
    city = _city_case(rng.choice(CITIES), "loct")
    text = (
        f"Новости дня, {_date(rng)}\n\n"
        f"В {city} открылась новая поликлиника на {rng.randint(200, 900)} посетителей в смену. "
        f"На строительство потрачено {_sum(rng.randint(10000000, 900000000))} руб.\n"
        f"До конца года в регионе отремонтируют {rng.randint(5, 40)} дорог и "
        f"{rng.randint(3, 20)} школ.\nСправочная служба администрации: {_hotline(rng)}."
    )
    return Example(f"var_{index:04d}", "letter", "clean_news", text, ())


def build_clean_salutation(rng: random.Random, index: int) -> Example:
    """Обращение без имени: «Уважаемые коллеги», «Уважаемый клиент» — не персона."""
    opening = rng.choice(("Уважаемые коллеги!", "Уважаемый клиент!", "Уважаемые пользователи!"))
    number = rng.randint(1000, 99999)
    text = (
        f"{opening}\n\nСообщаем, что заявка № {number} получена и взята в работу. "
        f"Срок рассмотрения — до {_date(rng)}, статус можно проверить по номеру заявки.\n"
        f"Дополнительная информация: {_hotline(rng)}, добавочный номер {rng.randint(100, 999)}."
    )
    return Example(f"var_{index:04d}", "letter", "clean_salutation", text, ())


def build_clean_purchase(rng: random.Random, index: int) -> Example:
    """Записка о закупке: номенклатурные номера, похожие на контакты, сумма и срок."""
    articles = ", ".join(_article(rng) for _ in range(rng.randint(2, 4)))
    text = (
        "Служебная записка\n\n"
        f"Прошу согласовать закупку на сумму {_sum(rng.randint(50000, 9000000))} руб. "
        f"Срок поставки — до {_date(rng)}.\n"
        f"Количество: {rng.randint(5, 400)} единиц; номенклатурные номера: {articles}.\n"
        f"Ответственный — отдел закупок, кабинет {rng.randint(10, 450)}."
    )
    return Example(f"var_{index:04d}", "document", "clean_purchase", text, ())


VARIETY_BUILDERS = [
    build_letter_salutation,
    build_letter_memo,
    build_letter_dear,
    build_letter_refund,
    build_letter_claim,
    build_document_order,
    build_document_card,
    build_document_statement,
    build_document_proxy,
    build_document_resume,
    build_interview_surname,
    build_interview_moving,
    build_interview_named,
    build_contract_service,
    build_clean_invoice,
    build_clean_support,
    build_clean_protocol,
    build_clean_price,
    build_clean_parcel_status,
    build_clean_dialogue,
    build_clean_news,
    build_clean_salutation,
    build_clean_purchase,
]


def build_variety_example(rng: random.Random, index: int) -> Example:
    """Чередует шаблоны по кругу — в малых выборках все шаблоны представлены."""
    return VARIETY_BUILDERS[index % len(VARIETY_BUILDERS)](rng, index)
