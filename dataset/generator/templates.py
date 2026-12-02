"""Шаблоны трёх жанров: письма, документы, фрагменты интервью.

Каждый шаблон — функция, собирающая текст из частей (строки и Slot).
Границы спанов и повторные упоминания (одинаковый entity_id) отслеживает render.

Ловушки (по ТЗ «похожие на контакты артефакты», «неоднозначные числа») — обычные
строки без Slot:热线ы вида 8-800-XXX-XX-XX, логины вида ivan.petrov-2024,
номера заказов и суммы остаются в тексте неразмеченными.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from dataset.generator.names_wide import person_forms
from dataset.generator.pii_gen import (
    generate_account,
    generate_card,
    generate_inn10,
    generate_inn12,
    generate_passport,
    generate_snils,
)
from dataset.generator.pools import CITIES, DOMAINS, EMAIL_LOCALS, STREETS
from dataset.generator.render import EntitySpan, Slot, render_parts


@dataclass(frozen=True)
class Example:
    example_id: str
    genre: str
    template: str
    text: str
    entities: tuple[EntitySpan, ...]


def _phone(rng: random.Random) -> str:
    return (
        f"+7 9{rng.randint(10, 99)} {rng.randint(100, 999)}-"
        f"{rng.randint(10, 99)}-{rng.randint(10, 99)}"
    )


def _email(rng: random.Random) -> str:
    return f"{rng.choice(EMAIL_LOCALS)}@{rng.choice(DOMAINS)}"


def _address(rng: random.Random) -> str:
    address = f"г. {rng.choice(CITIES)}, ул. {rng.choice(STREETS)}, д. {rng.randint(1, 99)}"
    if rng.random() < 0.5:
        address += f", кв. {rng.randint(1, 200)}"
    return address


def build_letter(rng: random.Random, index: int) -> Example:
    person = person_forms(rng)
    variant = rng.random()
    parts: list[str | Slot]
    template: str

    if variant < 0.12:
        # Без ПДн (обязательная категория ТЗ)
        parts = [
            "Здравствуйте!\n\n",
            f"Направляю отчёт по договору №{rng.randint(100, 999)} на согласование. ",
            f"Жду замечаний до {rng.randint(10, 28)}.11.2026.\n\n",
            "С уважением,\nОтдел делопроизводства",
        ]
        template = "letter_plain"
    elif variant < 0.35:
        # Напоминание: имя в двух падежах, сумма и срок — неоднозначные числа,
        # «горячая линия 8-800-XXX-XX-XX» — ловушка, похожая на контакт
        parts = [
            "Добрый день, ",
            Slot("PERSON", person["dat"], "e1"),
            "!\n\n",
            f"Напоминаем про оплату {rng.randint(50, 900)} 000 руб. ",
            f"по счёту №{rng.randint(1000, 9999)}. ",
            "Крайний срок — 20-е число. Вопросы — на горячую линию 8-800-XXX-XX-XX.\n\n",
            "С уважением, служба поддержки",
        ]
        template = "letter_reminder"
    elif variant < 0.5:
        # Служебный тикет: логин-идентификатор и номер тикета — ловушки
        parts = [
            "Тикет №",
            str(rng.randint(10000, 99999)),
            "\nЗаявитель: ",
            Slot("PERSON", person["nom"], "e1"),
            f" (логин {rng.choice(EMAIL_LOCALS)}-{rng.randint(2019, 2026)}).\n",
            "Проблема: не пришло уведомление на ",
            Slot("EMAIL", _email(rng), "e2"),
            ".\nКонтактный телефон: ",
            Slot("PHONE", _phone(rng), "e3"),
            ".",
        ]
        template = "letter_ticket"
    elif variant < 0.68:
        # Реквизиты оплаты: карта (Лун) и расчётный счёт; номер договора — ловушка
        card = generate_card(rng, grouped=rng.random() < 0.7)
        parts = [
            "Здравствуйте, ",
            Slot("PERSON", person["dat"], "e1"),
            "!\n\n",
            f"Оплата по договору №{rng.randint(100, 999)}: ",
            "карта ",
            Slot("DOC_ID", card, "e2"),
            " (получатель — ",
            Slot("PERSON", person["nom"], "e1"),
            "), расчётный счёт ",
            Slot("DOC_ID", generate_account(rng), "e3"),
            ", банк «Столичный».\n\n",
            "После оплаты пришлите чек на ",
            Slot("EMAIL", _email(rng), "e4"),
            ".",
        ]
        template = "letter_requisites"
    elif variant < 0.85:
        # Приглашение на встречу: время и кабинет — неоднозначные числа, адрес офиса
        parts = [
            "Приглашаем ",
            Slot("PERSON", person["acc"], "e1"),
            " на встречу с командой.\n\n",
            f"Когда: {rng.randint(10, 28)}.11.2026 в {rng.randint(10, 18)}:00, ",
            f"переговорная {rng.randint(1, 12)}.\n",
            "Где: ",
            Slot("ADDRESS", _address(rng), "e2"),
            ".\n\n",
            "Подтвердите участие по телефону ",
            Slot("PHONE", _phone(rng), "e3"),
            ".",
        ]
        template = "letter_meeting"
    else:
        parts = [
            "Здравствуйте, ",
            Slot("PERSON", person["dat"], "e1"),
            "!\n\n",
            f"Направляю акт сверки по договору №{rng.randint(100, 999)}. ",
            f"Просьба подписать и вернуть до {rng.randint(10, 28)}.12.2026.\n\n",
            "Связь со мной: тел. ",
            Slot("PHONE", _phone(rng), "e2"),
            ", почта ",
            Slot("EMAIL", _email(rng), "e3"),
            ".\n\nС уважением,\n",
            Slot("PERSON", person["nom"], "e1"),
            "\n",
        ]
        template = "letter_contact"

    text, spans = render_parts(parts)
    return Example(f"ex_{index:04d}", "letter", template, text, tuple(spans))


def build_document(rng: random.Random, index: int) -> Example:
    person = person_forms(rng)
    parts: list[str | Slot]
    template: str

    roll = rng.random()
    if roll < 0.35:
        # Справка: паспорт или СНИЛС (валидная контрольная сумма), адрес, контакты
        doc = generate_passport(rng) if rng.random() < 0.5 else generate_snils(rng)
        parts = [
            "СПРАВКА\n\n",
            "Дана ",
            Slot("PERSON", person["dat"], "e1"),
            ", документ ",
            Slot("DOC_ID", doc, "e2"),
            ", проживающему по адресу: ",
            Slot("ADDRESS", _address(rng), "e3"),
            ".\n\n",
            "Справка выдана для предъявления по месту требования.\n\n",
            "Контакты для связи: ",
            Slot("PHONE", _phone(rng), "e4"),
            ", ",
            Slot("EMAIL", _email(rng), "e5"),
            ".",
        ]
        template = "document_cert"
    elif roll < 0.7:
        # Заявление: валидный ИНН (10 или 12 цифр) + адрес; номер дела — ловушка
        inn = generate_inn10(rng) if rng.random() < 0.5 else generate_inn12(rng)
        parts = [
            "ЗАЯВЛЕНИЕ\n\n",
            "Заявитель: ",
            Slot("PERSON", person["nom"], "e1"),
            ", ИНН ",
            Slot("DOC_ID", inn, "e2"),
            ", адрес регистрации: ",
            Slot("ADDRESS", _address(rng), "e3"),
            ".\n\n",
            f"Прошу рассмотреть обращение по делу №{rng.randint(100000, 999999)}.\n",
            "Ответ направить на ",
            Slot("EMAIL", _email(rng), "e4"),
            ".",
        ]
        template = "document_application"
    else:
        # Акт выполненных работ: карта и счёт, подпись ФИО; номер акта — ловушка
        parts = [
            f"АКТ №{rng.randint(100, 999)} выполненных работ\n\n",
            "Исполнитель: ",
            Slot("PERSON", person["nom"], "e1"),
            ".\nОплата: карта ",
            Slot("DOC_ID", generate_card(rng, grouped=rng.random() < 0.5), "e2"),
            ", счёт ",
            Slot("DOC_ID", generate_account(rng), "e3"),
            ".\n\n",
            f"Сумма: {rng.randint(10, 500)} 000 руб. ",
            "Электронная копия — на ",
            Slot("EMAIL", _email(rng), "e4"),
            ".\n\nПодпись: ",
            Slot("PERSON", person["acc"], "e1"),
        ]
        template = "document_act"

    text, spans = render_parts(parts)
    return Example(f"ex_{index:04d}", "document", template, text, tuple(spans))


def build_interview(rng: random.Random, index: int) -> Example:
    person = person_forms(rng)
    parts: list[str | Slot]
    template: str

    roll = rng.random()
    if roll < 0.45:
        parts = [
            "Интервью с ",
            Slot("PERSON", person["nom"], "e1"),
            "\n\n",
            "— Где вы сейчас работаете?\n",
            "— В логистической компании, координирую поставки.\n\n",
            "— Где вы живёте?\n",
            "— В ",
            Slot("ADDRESS", f"г. {rng.choice(CITIES)}", "e2"),
            ", недавно переехал.\n\n",
            "— Как с вами связаться редакции?\n",
            "— Телефон ",
            Slot("PHONE", _phone(rng), "e3"),
            ", почта ",
            Slot("EMAIL", _email(rng), "e4"),
            ".",
        ]
        template = "interview_intro"
    elif roll < 0.8:
        # Рыхлый адрес (только улица) — сложный случай для детекции
        parts = [
            "Беседовал корреспондент с ",
            Slot("PERSON", person["acc"], "e1"),
            ".\n\n",
            "— Как добираетесь на работу?\n",
            f"— Живу на улице {rng.choice(STREETS)}, рядом с парком, до офиса пешком.\n\n",
            "— Как читатели могут вам написать?\n",
            "— На почту ",
            Slot("EMAIL", _email(rng), "e2"),
            ", отвечаю сам. Телефон для срочных вопросов: ",
            Slot("PHONE", _phone(rng), "e3"),
            ".",
        ]
        template = "interview_loose"
    else:
        # Командировка: два адреса и паспорт; номер рейса — ловушка
        parts = [
            "Из командировочного дневника ",
            Slot("PERSON", person["dat"], "e1"),
            f".\n\nРейс SU-{rng.randint(1000, 9999)} вылетел по расписанию. Из ",
            Slot("ADDRESS", f"г. {rng.choice(CITIES)}", "e2"),
            " прибыли в ",
            Slot("ADDRESS", f"г. {rng.choice(CITIES)}", "e3"),
            ".\n\n",
            "Для брони отеля администратор просил паспорт: ",
            Slot("DOC_ID", generate_passport(rng), "e4"),
            ". Контакты для связи: ",
            Slot("PHONE", _phone(rng), "e5"),
            ".",
        ]
        template = "interview_trip"

    text, spans = render_parts(parts)
    return Example(f"ex_{index:04d}", "interview", template, text, tuple(spans))


def build_contract(rng: random.Random, index: int) -> Example:
    """Договор купли-продажи (по мотивам реальных ДКП): полное ФИО с отчеством,
    паспорт с «№», ПТС/СТС с буквенной серией, адреса, суммы-ловушки.
    VIN и госномер — транспортные идентификаторы вне 5 типов ТЗ: не размечены.
    """
    seller = person_forms(rng)
    buyer = person_forms(rng)
    series = rng.choice(["ХЕ", "АА", "МЕ", "ОР"])
    seller_doc = f"{rng.randint(10, 99)} {series} № {rng.randint(100000, 999999)}"
    stc_series = rng.choice(["ХЕ", "АА", "МЕ", "ОР"])
    stc = f"{rng.randint(10, 99)} {stc_series} № {rng.randint(100000, 999999)}"
    parts: list[str | Slot] = [
        "Договор купли-продажи автомобиля\n\n",
        "Мы, Продавец ",
        Slot("PERSON", seller["nom"], "e1"),
        ",\nдата рождения ",
        f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(1955, 2000)}",
        ", проживающий по адресу ",
        Slot("ADDRESS", _address(rng), "e2"),
        ",\nпаспорт:серии ",
        Slot("DOC_ID", f"{rng.randint(1000, 9999)} № {rng.randint(100000, 999999)}", "e3"),
        "\nи Покупатель ",
        Slot("PERSON", buyer["nom"], "e4"),
        ",\nдата рождения ",
        f"{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(1955, 2000)}",
        ", проживающий по адресу ",
        Slot("ADDRESS", _address(rng), "e5"),
        ".\n\n",
        f"Регистрационный знак А {rng.randint(100, 999)} АА {rng.randint(1, 99)}, "
        f"VIN X{rng.choice('WOT')}{rng.randint(1000000000, 9999999999)}{rng.choice('ABCDEFGH')}. ",
        "Транспортное средство принадлежит Продавцу на основании паспорта транспортного "
        "средства серии ",
        Slot("DOC_ID", seller_doc, "e6"),
        " и свидетельства о регистрации серии ",
        Slot("DOC_ID", stc, "e7"),
        f".\n\nЗа проданный автомобиль Продавцу денны в сумме {rng.randint(50, 900)} 000 р. ",
        "Договор составлен в трех экземплярах.",
    ]
    text, spans = render_parts(parts)
    return Example(f"ex_{index:04d}", "contract", "contract_dkp", text, tuple(spans))


BUILDERS: list = [build_letter, build_document, build_interview, build_contract]


def build_example(rng: random.Random, index: int) -> Example:
    """Циклически чередует жанры, чтобы малые выборки были сбалансированы."""
    builder = BUILDERS[index % len(BUILDERS)]
    return builder(rng, index)


# --- Контрольные шаблоны (ТЗ: шаблоны контрольных документов отличаются) ---


def build_control_letter(rng: random.Random, index: int) -> Example:
    """Контрольное письмо-подтверждение: имя в дательном, телефон, ловушка-заказ."""
    person = person_forms(rng)
    parts = [
        "Подтверждение №",
        str(rng.randint(100, 999)),
        "\nУважаемый ",
        Slot("PERSON", person["dat"], "e1"),
        "!\n\n",
        f"Ваш заказ {rng.randint(10000, 99999)} принят в обработку. ",
        "Менеджер свяжется с вами по номеру ",
        Slot("PHONE", _phone(rng), "e2"),
        ".\n\n",
        "Электронная копия и чек будут отправлены на ",
        Slot("EMAIL", _email(rng), "e3"),
        ". Для получения заказа предъявите паспорт ",
        Slot("DOC_ID", generate_passport(rng), "e4"),
        ".\n\n",
        "Служба доставки",
    ]
    text, spans = render_parts(parts)
    return Example(f"ctl_{index:04d}", "letter", "control_letter_confirm", text, tuple(spans))


def build_control_document(rng: random.Random, index: int) -> Example:
    """Контрольная доверенность: имя дважды, валидный паспорт, адрес."""
    person = person_forms(rng)
    parts = [
        "ДОВЕРЕННОСТЬ\n\n",
        "Я, ",
        Slot("PERSON", person["nom"], "e1"),
        ", документ ",
        Slot("DOC_ID", generate_passport(rng), "e2"),
        ", зарегистрирован(а) по адресу: ",
        Slot("ADDRESS", _address(rng), "e3"),
        ", доверяю получить корреспонденцию.\n\n",
        "Контакт для связи: ",
        Slot("EMAIL", _email(rng), "e4"),
        ". Дата: ",
        f"{rng.randint(10, 28)}.12.2026",
    ]
    text, spans = render_parts(parts)
    return Example(f"ctl_{index:04d}", "document", "control_document_proxy", text, tuple(spans))


def build_control_interview(rng: random.Random, index: int) -> Example:
    """Контрольное интервью: имя в винительном, город-адрес, телефон."""
    person = person_forms(rng)
    parts = [
        "Корреспондент встретился с ",
        Slot("PERSON", person["acc"], "e1"),
        " у него дома.\n\n",
        "— Давно живёте в ",
        Slot("ADDRESS", f"г. {rng.choice(CITIES)}", "e2"),
        "?\n— Пять лет.\n\n",
        "— Телефон для читателей: ",
        Slot("PHONE", _phone(rng), "e3"),
        ".\n\n",
        "Гонорар перечислим на карту ",
        Slot("DOC_ID", generate_card(rng, grouped=rng.random() < 0.5), "e4"),
        ", вопросы по тексту интервью — на ",
        Slot("EMAIL", _email(rng), "e5"),
        ".",
    ]
    text, spans = render_parts(parts)
    return Example(f"ctl_{index:04d}", "interview", "control_interview_home", text, tuple(spans))


CONTROL_BUILDERS: list = [build_control_letter, build_control_document, build_control_interview]


def build_control_example(rng: random.Random, index: int) -> Example:
    builder = CONTROL_BUILDERS[index % len(CONTROL_BUILDERS)]
    return builder(rng, index)
