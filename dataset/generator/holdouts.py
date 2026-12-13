"""Контрольные шаблоны разнообразия (v5) — в обучении их нет.

Три уровня контроля:

- разработка — control_variety и control_clean: на них разбирались ошибки первой модели,
  обученной на v5; после этого они считаются «виденными» и служат для отбора моделей;
- первый экзамен — control_exam и control_exam_clean: оценивался один раз для четырёх
  кандидатов и развёл двух финалистов, после чего тоже стал «виденным»;
- второй экзамен — control_exam2 и control_exam2_clean: подтверждение финалиста,
  выбранного после первого экзамена; оценивается один раз, ошибки по нему не разбираются.

Ловушки не размечаются (см. variety.py).
"""

from __future__ import annotations

import random

from dataset.generator.pii_gen import generate_card
from dataset.generator.pools import CITIES
from dataset.generator.render import Slot, render_parts
from dataset.generator.templates import Example
from dataset.generator.variety import (
    BIK,
    CORR,
    _address,
    _birth_date,
    _card,
    _city_case,
    _date,
    _dates,
    _email,
    _hotline,
    _passport,
    _phone,
    _sum,
    _tracking,
    person,
    salutation,
)

# --- Виденный контроль: с него начинался разбор ошибок ---


def build_control_letter_approval(rng: random.Random, index: int) -> Example:
    """Письмо-решение: обращение по имени и отчеству, адрес и паспорт для получения."""
    who = person(rng, with_patronymic=True)
    claim, pickup = _dates(rng, 2)
    parts: list[str | Slot] = [
        f"Уведомление № {rng.randint(1000, 99999)}\n{salutation(rng, who)} ",
        Slot("PERSON", who.named_patronymic, "e1"),
        f"!\n\nВаша заявка от {claim} одобрена. Получить документы можно с {pickup} по адресу: ",
        Slot("ADDRESS", _address(rng), "e2"),
        ".\nПри себе нужно иметь паспорт ",
        Slot("DOC_ID", _passport(rng), "e3"),
        ".\n\nВопросы: тел. ",
        Slot("PHONE", _phone(rng), "e4"),
        ", эл. почта ",
        Slot("EMAIL", _email(rng), "e5"),
        ".\n\nУправление по работе с заявителями",
    ]
    text, spans = render_parts(parts)
    return Example(f"ctlv_{index:04d}", "letter", "control_letter_approval", text, tuple(spans))


def build_control_questionnaire(rng: random.Random, index: int) -> Example:
    """Анкета: ФИО, адрес, телефон, почта; согласие датировано — ловушка."""
    who = person(rng)
    parts: list[str | Slot] = [
        "АНКЕТА УЧАСТНИКА\n\nФамилия, имя, отчество: ",
        Slot("PERSON", who.reversed_nom, "e1"),
        "\nМесто жительства: ",
        Slot("ADDRESS", _address(rng), "e2"),
        "\nСотовый: ",
        Slot("PHONE", _phone(rng), "e3"),
        "\nЭл. адрес: ",
        Slot("EMAIL", _email(rng), "e4"),
        f"\nСогласие на обработку данных дано {_date(rng)}. Подпись: ",
        Slot("PERSON", who.initials_nom, "e1"),
    ]
    text, spans = render_parts(parts)
    return Example(f"ctlv_{index:04d}", "document", "control_questionnaire", text, tuple(spans))


def build_control_interview_final(rng: random.Random, index: int) -> Example:
    """Интервью: реплика без имени, город, контакты, паспорт для конкурса, фамилия в подписи."""
    guest = person(rng)
    parts: list[str | Slot] = [
        "Беседа с финалистом конкурса\n\n— Представьтесь, пожалуйста.\n— ",
        Slot("PERSON", guest.full_nom, "e1"),
        ", проживаю в ",
        Slot("ADDRESS", f"г. {_city_case(rng.choice(CITIES), 'loct')}", "e2"),
        ".\n— Как с вами связаться?\n— Мой телефон ",
        Slot("PHONE", _phone(rng), "e3"),
        ", почта ",
        Slot("EMAIL", _email(rng), "e4"),
        ".\n— Документы для участия отправили?\n— Да, паспорт ",
        Slot("DOC_ID", _passport(rng), "e5"),
        ".\n\nЗаписал корреспондент. Собеседник — ",
        Slot("PERSON", guest.surname_nom, "e1"),
        ".",
    ]
    text, spans = render_parts(parts)
    return Example(f"ctlv_{index:04d}", "interview", "control_interview_final", text, tuple(spans))


def build_control_clean_notice(rng: random.Random, index: int) -> Example:
    """Уведомление о работах: даты, время, горячая линия с добавочным номером, код запроса."""
    text = (
        f"Уведомление о плановых работах № {rng.randint(1000, 9999)}\n\n"
        f"С {rng.randint(1, 4)}:00 до {rng.randint(5, 8)}:00 {_date(rng)} на серверах проводятся "
        "плановые работы. Доступ к личному кабинету может быть недоступен около 30 минут.\n"
        f"Справочная служба: {_hotline(rng)}, добавочный номер {rng.randint(100, 999)}. "
        f"Код уведомления: SRV-{rng.randint(100000, 999999)}."
    )
    return Example(f"ctlc_{index:04d}", "letter", "control_clean_notice", text, ())


def build_control_clean_schedule(rng: random.Random, index: int) -> Example:
    """Расписание: пары, аудитории и группы; добавочный номер секретариата."""
    subjects = (
        "высшая математика",
        "теория вероятностей",
        "базы данных",
        "экономика",
        "английский язык",
    )
    # пары по 90 минут в чётные часы — пересечений по времени нет
    rows = [
        f"{start:02d}:00–{start + 1:02d}:30 — {rng.choice(subjects)}, аудитория "
        f"{rng.randint(100, 500)}"
        for start in sorted(rng.sample(range(8, 19, 2), rng.randint(3, 5)))
    ]
    group = rng.choice(("БИ-231", "МО-31", "ИТ-204", "ЭК-112"))
    text = (
        f"Расписание занятий на {_date(rng)}\n\n"
        + "\n".join(rows)
        + f"\n\nГруппа: {group}. Справки у секретариата: доб. {rng.randint(10, 99)}-"
        f"{rng.randint(10, 99)}."
    )
    return Example(f"ctlc_{index:04d}", "document", "control_clean_schedule", text, ())


def build_control_clean_parcel(rng: random.Random, index: int) -> Example:
    """Статус заказа: трек-код, суммы, время доставки и номер обращения."""
    start = rng.randint(9, 17)
    handover, delivery = _dates(rng, 2)
    text = (
        f"Заказ № {rng.randint(1000000, 9999999)}: передан в доставку {handover}.\n"
        f"Трек-код: {_tracking(rng)}. Ожидаемая доставка: {delivery}, с {start:02d}:00 до "
        f"{start + 2:02d}:00. Сумма к оплате: {_sum(rng.randint(1000, 900000))} руб.\n"
        f"Оценка доставки: {rng.randint(1, 5)} из 5. Отзыв можно оставить по номеру обращения "
        f"{rng.randint(10000, 99999)}."
    )
    return Example(f"ctlc_{index:04d}", "document", "control_clean_parcel", text, ())


DEV_VARIETY_BUILDERS = [
    build_control_letter_approval,
    build_control_questionnaire,
    build_control_interview_final,
]
DEV_CLEAN_BUILDERS = [
    build_control_clean_notice,
    build_control_clean_schedule,
    build_control_clean_parcel,
]


# --- Экзамен: оценивается один раз, ошибки по нему не разбираются до заморозки модели ---


def build_exam_chat(rng: random.Random, index: int) -> Example:
    """Чат поддержки: клиент дважды, контакты; номер заказа и горячая линия — ловушки."""
    client = person(rng)
    parts: list[str | Slot] = [
        "Чат с поддержкой\n\nОператор: Здравствуйте! Как я могу к вам обращаться?\nКлиент: ",
        Slot("PERSON", client.full_nom, "e1"),
        f", заказ № {rng.randint(100000, 999999)}.\nОператор: ",
        Slot("PERSON", client.first_dat, "e1"),
        ", спасибо. Подскажите номер телефона для связи.\nКлиент: ",
        Slot("PHONE", _phone(rng), "e2"),
        ". Продублирую на почту ",
        Slot("EMAIL", _email(rng), "e3"),
        f".\nОператор: Заявка принята. Горячая линия: {_hotline(rng)}.",
    ]
    text, spans = render_parts(parts)
    return Example(f"exam_{index:04d}", "letter", "exam_chat", text, tuple(spans))


def build_exam_cover_letter(rng: random.Random, index: int) -> Example:
    """Сопроводительное письмо: «Меня зовут …», адрес перед точкой, паспорт, подпись."""
    who = person(rng)
    parts: list[str | Slot] = [
        "Сопроводительное письмо\n\nЗдравствуйте!\nМеня зовут ",
        Slot("PERSON", who.reversed_nom, "e1"),
        ", я живу по адресу ",
        Slot("ADDRESS", _address(rng), "e2"),
        ". Прошу рассмотреть мою кандидатуру на вакансию.\nПаспорт (для трудового договора): ",
        Slot("DOC_ID", _passport(rng), "e3"),
        "\nТелефон: ",
        Slot("PHONE", _phone(rng), "e4"),
        ", почта: ",
        Slot("EMAIL", _email(rng), "e5"),
        f"\n\nДата: {_date(rng)}\nС уважением,\n",
        Slot("PERSON", who.initials_nom, "e1"),
    ]
    text, spans = render_parts(parts)
    return Example(f"exam_{index:04d}", "letter", "exam_cover_letter", text, tuple(spans))


def build_exam_medical(rng: random.Random, index: int) -> Example:
    """Выписка: пациент с полисом и адресом, врач; дата рождения — ловушка."""
    patient, doctor = person(rng), person(rng)
    parts: list[str | Slot] = [
        "ВЫПИСКА ИЗ КАРТЫ\n\nПациент: ",
        Slot("PERSON", patient.reversed_nom, "e1"),
        f"\nДата рождения: {_birth_date(rng)}\nАдрес: ",
        Slot("ADDRESS", _address(rng), "e2"),
        "\nПолис ОМС: ",
        Slot("DOC_ID", generate_card(rng, grouped=False), "e3"),
        "\nТелефон: ",
        Slot("PHONE", _phone(rng), "e4"),
        "\n\nЛечащий врач: ",
        Slot("PERSON", doctor.reversed_nom, "e5"),
        "\nПодпись: ",
        Slot("PERSON", doctor.initials_nom, "e5"),
    ]
    text, spans = render_parts(parts)
    return Example(f"exam_{index:04d}", "document", "exam_medical", text, tuple(spans))


def build_exam_clean_invitation(rng: random.Random, index: int) -> Example:
    """Приглашение на совещание: дата, время, конференц-связь 8-800 с кодом, кабинет."""
    start = rng.randint(9, 17)
    text = (
        f"Приглашение на совещание\n\n{_date(rng)} в {start:02d}:00 состоится плановое совещание. "
        f"Подключение по телефону: {_hotline(rng)}, "
        f"код конференции {rng.randint(100000, 999999)}#.\n"
        "Повестка: итоги месяца, загрузка команды, риски.\n"
        f"Присутствие — кабинет {rng.randint(10, 400)}, продолжительность — "
        f"{rng.randint(30, 90)} минут."
    )
    return Example(f"examc_{index:04d}", "letter", "exam_clean_invitation", text, ())


def build_exam_clean_weekly(rng: random.Random, index: int) -> Example:
    """Итоги недели: обращения, время ответа, оценка, сумма — только числа."""
    text = (
        "Итоги недели\n\n"
        f"За неделю в сервисный центр поступило {rng.randint(50, 900)} обращений. "
        f"Среднее время ответа — {rng.randint(5, 40)} минут, оценка качества — "
        f"{rng.randint(3, 5)} из 5.\n"
        f"Сумма собранных пожертвований — {_sum(rng.randint(10000, 900000))} руб. "
        f"Отчёт опубликован {_date(rng)}."
    )
    return Example(f"examc_{index:04d}", "letter", "exam_clean_weekly", text, ())


def build_exam_clean_org_contract(rng: random.Random, index: int) -> Example:
    """Договор между организациями: номер, сумма, НДС, БИК и к/с, горячая линия."""
    total = rng.randint(100000, 9000000)
    text = (
        f"ДОГОВОР № {rng.randint(100, 999)} поставки\n\n"
        "Поставщик: ООО «Ромашка». Покупатель: АО «Вектор».\n"
        f"Сумма: {_sum(total)} руб., в том числе НДС 20 % — {_sum(round(total * 20 / 120))} руб.\n"
        f"Реквизиты для оплаты: БИК {BIK}, к/с {CORR}.\n"
        f"Горячая линия для контрагентов: {_hotline(rng)}.\nАкт подписан {_date(rng)}."
    )
    return Example(f"examc_{index:04d}", "contract", "exam_clean_org_contract", text, ())


def build_exam_clean_delivery(rng: random.Random, index: int) -> Example:
    """Уведомление об отправлении: трек-код, срок хранения, номер обращения."""
    shipped, arrival = _dates(rng, 2)
    text = (
        "Уведомление об отправлении\n\n"
        f"Ваша посылка покинула склад {shipped}. Отслеживание: {_tracking(rng)}.\n"
        f"Примерная дата прибытия — {arrival}. Хранение в пункте выдачи — "
        f"{rng.randint(3, 14)} дней.\n"
        f"Оценить доставку можно в приложении или по номеру обращения "
        f"{rng.randint(10000, 99999)}."
    )
    return Example(f"examc_{index:04d}", "document", "exam_clean_delivery", text, ())


EXAM_BUILDERS = [build_exam_chat, build_exam_cover_letter, build_exam_medical]
EXAM_CLEAN_BUILDERS = [
    build_exam_clean_invitation,
    build_exam_clean_weekly,
    build_exam_clean_org_contract,
    build_exam_clean_delivery,
]


def build_dev_variety_example(rng: random.Random, index: int) -> Example:
    return DEV_VARIETY_BUILDERS[index % len(DEV_VARIETY_BUILDERS)](rng, index)


def build_dev_clean_example(rng: random.Random, index: int) -> Example:
    return DEV_CLEAN_BUILDERS[index % len(DEV_CLEAN_BUILDERS)](rng, index)


def build_exam_example(rng: random.Random, index: int) -> Example:
    return EXAM_BUILDERS[index % len(EXAM_BUILDERS)](rng, index)


def build_exam_clean_example(rng: random.Random, index: int) -> Example:
    return EXAM_CLEAN_BUILDERS[index % len(EXAM_CLEAN_BUILDERS)](rng, index)


# --- Второй экзамен: подтверждение финалиста, выбранного после первого экзамена ---


def build_exam2_order(rng: random.Random, index: int) -> Example:
    """Заказ магазина: покупатель, карта оплаты, адрес; номер заказа и горячая линия — ловушки."""
    client = person(rng)
    parts: list[str | Slot] = [
        f"Заказ № {rng.randint(100000, 999999)} от {_date(rng)}\n\nПокупатель: ",
        Slot("PERSON", client.full_dat, "e1"),
        ", укажите телефон для связи: ",
        Slot("PHONE", _phone(rng), "e2"),
        ". Доставка по адресу: ",
        Slot("ADDRESS", _address(rng), "e3"),
        ". Оплата картой ",
        Slot("DOC_ID", _card(rng), "e4"),
        f".\n\nГорячая линия магазина: {_hotline(rng)}.",
    ]
    text, spans = render_parts(parts)
    return Example(f"exam2_{index:04d}", "letter", "exam2_order", text, tuple(spans))


def build_exam2_hotel(rng: random.Random, index: int) -> Example:
    """Бронь отеля: гость дважды, паспорт, контакты; даты заезда и номер брони — ловушки."""
    guest = person(rng)
    checkin, checkout = _dates(rng, 2)
    parts: list[str | Slot] = [
        f"Бронирование № {rng.randint(10000, 99999)}\n\nГость: ",
        Slot("PERSON", guest.reversed_nom, "e1"),
        ", паспорт ",
        Slot("DOC_ID", _passport(rng), "e2"),
        f".\nЗаезд {checkin}, выезд {checkout}, завтрак включён.\nТелефон ",
        Slot("PHONE", _phone(rng), "e3"),
        ", почта ",
        Slot("EMAIL", _email(rng), "e4"),
        ".\n\nПодпись гостя: ",
        Slot("PERSON", guest.initials_nom, "e1"),
    ]
    text, spans = render_parts(parts)
    return Example(f"exam2_{index:04d}", "document", "exam2_hotel", text, tuple(spans))


def build_exam2_reference(rng: random.Random, index: int) -> Example:
    """Характеристика: сотрудник трижды, руководитель, адрес; даты — ловушки."""
    worker, manager = person(rng), person(rng)
    parts: list[str | Slot] = [
        "ХАРАКТЕРИСТИКА\n\nВыдана ",
        Slot("PERSON", worker.full_dat, "e1"),
        f", дата рождения {_birth_date(rng)}.\n",
        Slot("PERSON", worker.first_nom, "e1"),
        " работает инженером третий год, проживает по адресу: ",
        Slot("ADDRESS", _address(rng), "e2"),
        ".\n\nРуководитель: ",
        Slot("PERSON", manager.full_nom, "e3"),
        ", тел. ",
        Slot("PHONE", _phone(rng), "e4"),
        ", e-mail ",
        Slot("EMAIL", _email(rng), "e5"),
        f".\n\nДата: {_date(rng)}",
    ]
    text, spans = render_parts(parts)
    return Example(f"exam2_{index:04d}", "document", "exam2_reference", text, tuple(spans))


def build_exam2_clean_tariff(rng: random.Random, index: int) -> Example:
    """Тарифы оператора: минуты, гигабайты, цена; подключение по горячей линии."""
    text = (
        "Тарифы для новых абонентов\n\n"
        f"«Базовый»: {rng.randint(100, 600)} минут, {rng.randint(5, 50)} ГБ, "
        f"{_sum(rng.randint(200, 700))} руб. в месяц.\n"
        f"«Выгодный»: {rng.randint(600, 2000)} минут, {rng.randint(50, 300)} ГБ, "
        f"{_sum(rng.randint(300, 1000))} руб. в месяц.\n"
        f"Подключение по номеру {_hotline(rng)}, код предложения {rng.randint(100000, 999999)}."
    )
    return Example(f"exam2c_{index:04d}", "letter", "exam2_clean_tariff", text, ())


def build_exam2_clean_library(rng: random.Random, index: int) -> Example:
    """Режим работы библиотеки: дни, часы, залы, добавочный номер."""
    start, end = rng.randint(8, 11), rng.randint(18, 21)
    text = (
        "Библиотека: режим работы\n\n"
        f"Понедельник–пятница: с {start:02d}:00 до {end:02d}:00, суббота: с "
        f"{start + 1:02d}:00 до {end - 2:02d}:00, воскресенье — выходной.\n"
        f"Читальный зал — аудитория {rng.randint(100, 500)}, абонемент — аудитория "
        f"{rng.randint(100, 500)}.\nСправки по телефону: {_hotline(rng)}, добавочный "
        f"{rng.randint(100, 999)}."
    )
    return Example(f"exam2c_{index:04d}", "document", "exam2_clean_library", text, ())


def build_exam2_clean_weather(rng: random.Random, index: int) -> Example:
    """Прогноз погоды: даты, температуры, ветер; телефон службы информирования."""
    text = (
        f"Прогноз погоды на {_date(rng)}\n\n"
        f"Температура ночью {rng.randint(-15, 10)}…{rng.randint(0, 15)} °C, днём "
        f"{rng.randint(0, 15)}…{rng.randint(10, 30)} °C.\n"
        f"Ветер {rng.randint(1, 15)} м/с, вероятность осадков {rng.randint(10, 90)} %.\n"
        f"Данные обновлены в {rng.randint(6, 12)}:00. Служба информирования: {_hotline(rng)}."
    )
    return Example(f"exam2c_{index:04d}", "letter", "exam2_clean_weather", text, ())


def build_exam2_clean_waybill(rng: random.Random, index: int) -> Example:
    """Транспортная накладная между организациями: номера, масса, даты, трек-код."""
    loading, unloading = _dates(rng, 2)
    text = (
        f"ТРАНСПОРТНАЯ НАКЛАДНАЯ № {rng.randint(1000, 9999)}\n\n"
        "Грузоотправитель: ООО «Вектор». Грузополучатель: АО «Гарант».\n"
        f"Масса груза: {rng.randint(1, 20)},{rng.randint(0, 9)} т; мест: {rng.randint(1, 40)}.\n"
        f"Погрузка {loading}, выгрузка {unloading}. Отслеживание: {_tracking(rng)}.\n"
        f"Стоимость перевозки: {_sum(rng.randint(10000, 900000))} руб."
    )
    return Example(f"exam2c_{index:04d}", "contract", "exam2_clean_waybill", text, ())


EXAM2_BUILDERS = [build_exam2_order, build_exam2_hotel, build_exam2_reference]
EXAM2_CLEAN_BUILDERS = [
    build_exam2_clean_tariff,
    build_exam2_clean_library,
    build_exam2_clean_weather,
    build_exam2_clean_waybill,
]


def build_exam2_example(rng: random.Random, index: int) -> Example:
    return EXAM2_BUILDERS[index % len(EXAM2_BUILDERS)](rng, index)


def build_exam2_clean_example(rng: random.Random, index: int) -> Example:
    return EXAM2_CLEAN_BUILDERS[index % len(EXAM2_CLEAN_BUILDERS)](rng, index)
