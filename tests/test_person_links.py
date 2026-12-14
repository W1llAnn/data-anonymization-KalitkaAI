"""Разные записи одного человека — один маркер (ТЗ п.1): полное имя, фамилия, инициалы.

Правила находят только словарные имена, поэтому детектор заменён списком упоминаний.
"""

from __future__ import annotations

import pytest

from anongw.anonymizer.normalize import normalize_person
from anongw.anonymizer.persistent import PersistentAnonymizer, PersonIndex, same_person
from anongw.contracts import AnonymizationResult, EntityType, Marker, Span
from anongw.mapping.store import InMemoryMappingStore
from anongw.restorer.service import MappingRestorer

pytestmark = pytest.mark.unit


class ScriptedPersons(PersistentAnonymizer):
    """Персоны — ровно перечисленные упоминания, в порядке появления в тексте."""

    def __init__(self, store: InMemoryMappingStore, mentions: list[str]) -> None:
        super().__init__(store)
        self._mentions = mentions

    def _spans(self, text: str) -> list[Span]:
        spans, cursor = [], 0
        for mention in self._mentions:
            start = text.index(mention, cursor)
            spans.append(Span(start, start + len(mention), EntityType.PERSON, mention))
            cursor = start + len(mention)
        return spans


async def anonymized(text: str, mentions: list[str], store: InMemoryMappingStore | None = None):
    store = store or InMemoryMappingStore()
    return await ScriptedPersons(store, mentions).anonymize(text, user_id="u", context_id="c")


@pytest.mark.parametrize(
    ("known", "mention"),
    [
        ("Фавстина Чеберева", "Ф. Чеберева"),  # инициал с фамилией
        ("Фавстина Чеберева", "Чеберевой"),  # фамилия в другом падеже
        ("Пинигина Кириана Мариановна", "Кириану"),  # одно имя
        ("Младан Каратыгин", "М. Каратыгину"),
        ("Каратыгин", "Младан Каратыгин"),  # полное имя после одной фамилии
        ("И. И. Аленин", "Иоганнес Иоганнесович Аленин"),
        ("И. И. Аленин", "И. Аленин"),
        ("Иванов Иван Викторович", "Иванов Иван"),
        ("Иванов Иван Викторович", "Иванов Викторович"),  # имя и отчество
        ("Аржанухин Цэрэндорж", "Цэрэндоржу"),  # лучший разбор падежа — глагол
        ("Тишкевич Дарий", "Дарию"),
        ("Кибальникам Кальману Кальмановичу", "Кальман"),
        ("Сведенцева Мариетта Жеромововна", "Сведенцевой"),
        ("Пол Васичев", "П. Васичеву"),
        ("Крыгина Гая", "Гаю"),  # короткое имя: падеж меняет последнюю букву
        ("Светланину Лоту", "Лота"),
        ("Курисов Ной", "Ною"),
    ],
)
def test_writings_of_one_person_match(known: str, mention: str) -> None:
    assert same_person(known, mention)
    assert same_person(mention, known)  # какая запись встретилась раньше — не важно


@pytest.mark.parametrize(
    ("known", "mention"),
    [
        ("Младан Каратыгин", "К. Каратыгин"),  # другая буква имени
        ("Олег", "Олеговне Марии"),  # слово внутри слова — не совпадение
        ("Иванов Иван Викторович", "Кузнецов Артём Петровна"),
        ("Иванов Иван", "Иванов Артём"),  # общая фамилия, разные имена
        ("К. И. Иванов", "И. К. Иванов"),  # инициалы переставлены
        ("Сведенцев Антон Петрович", "Сведенцевым Антоном"),  # «сведенец» — другой словарный корень
    ],
)
def test_different_people_do_not_match(known: str, mention: str) -> None:
    assert not same_person(known, mention)
    assert not same_person(mention, known)


def test_patronymic_initial_needs_a_matching_word() -> None:
    """«Иоганнес Аленин» после «И. И. Аленин»: инициал отчества остался без пары."""
    assert not same_person("И. И. Аленин", "Иоганнес Аленин")


async def test_shortened_mentions_in_one_text_share_the_marker() -> None:
    """Раньше поиск смотрел только в хранилище, а маркеры текста попадали туда после
    обработки — внутри одного текста сокращённое упоминание всегда получало новый номер."""
    text = (
        "Заявление Сведенцевой Мариетты Жеромововны. Сведенцева просит пересчёт. "
        "Сведенцеву уведомить."
    )
    result = await anonymized(
        text, ["Сведенцевой Мариетты Жеромововны", "Сведенцева", "Сведенцеву"]
    )

    assert result.text == "Заявление PERSON_1. PERSON_1 просит пересчёт. PERSON_1 уведомить."
    assert [marker.marker for marker in result.markers] == ["PERSON_1"]


async def test_initials_with_surname_follow_the_full_name() -> None:
    text = "Уважаемый Младан Каратыгин! М. Каратыгину сообщаем."
    result = await anonymized(text, ["Младан Каратыгин", "М. Каратыгину"])

    assert result.text == "Уважаемый PERSON_1! PERSON_1 сообщаем."


async def test_short_writing_first_full_name_later() -> None:
    text = "Каратыгину М. передать. Младан Каратыгин родился в 1980 году."
    result = await anonymized(text, ["Каратыгину М.", "Младан Каратыгин"])

    assert result.text == "PERSON_1 передать. PERSON_1 родился в 1980 году."


async def test_surname_alone_is_ambiguous_with_two_people() -> None:
    text = (
        "Сведенцева Мариетта Жеромововна и Сведенцева Анна Петровна подписали. "
        "Сведенцевой выдать копию."
    )
    mentions = ["Сведенцева Мариетта Жеромововна", "Сведенцева Анна Петровна", "Сведенцевой"]
    result = await anonymized(text, mentions)

    # чья фамилия — не понять: у упоминания свой маркер, двоих не смешиваем
    assert result.text == "PERSON_1 и PERSON_2 подписали. PERSON_3 выдать копию."


async def test_other_initial_is_another_person() -> None:
    text = "Младан Каратыгин и К. Каратыгин"
    result = await anonymized(text, ["Младан Каратыгин", "К. Каратыгин"])

    assert result.text == "PERSON_1 и PERSON_2"


async def test_word_inside_another_word_is_not_a_repeat() -> None:
    text = "Олегу передать. Олеговне Марии позвонить."
    result = await anonymized(text, ["Олегу", "Олеговне Марии"])

    assert result.text == "PERSON_1 передать. PERSON_2 позвонить."


async def test_markers_in_the_text_are_not_anonymized_again() -> None:
    """Второй ход диалога: «PERSON_1» и «PHONE_1» в присланном тексте — служебные лексемы.
    Детектор (так делает модель) срабатывает на них — и маркер получал новый номер (T-068)."""
    store = InMemoryMappingStore()
    first = await anonymized("Ивану Петрову", ["Ивану Петрову"], store)
    text = "PERSON_1 прислал документ, тел. PHONE_1"
    detector = ScriptedPersons(store, ["PERSON_1", "PHONE_1"])

    result = await detector.anonymize(text, user_id="u", context_id="c")

    assert first.text == "PERSON_1"
    assert result.text == text
    assert not result.markers
    assert detector.spans(text) == []  # и для выбора контекста — те же спаны


async def test_span_touching_a_marker_is_cut_at_its_edge() -> None:
    """Спан, захвативший маркер вместе с настоящим значением: значение закрывается, маркер цел."""
    detector = ScriptedPersons(
        InMemoryMappingStore(), ["Ивану Петрову ADDRESS_1", "DOC_ID_1 завтра"]
    )
    text = "Ивану Петрову ADDRESS_1, придёт DOC_ID_1 завтра"

    result = await detector.anonymize(text, user_id="u", context_id="c")

    assert result.text == "PERSON_1 ADDRESS_1, придёт DOC_ID_1 PERSON_2"
    assert [marker.original_value for marker in result.markers] == ["Ивану Петрову", "завтра"]


async def test_link_survives_to_the_next_request_of_the_context() -> None:
    store = InMemoryMappingStore()
    first = await anonymized("Младан Каратыгин", ["Младан Каратыгин"], store)
    second = await ScriptedPersons(store, ["М. Каратыгину"]).anonymize(
        "М. Каратыгину выдать", user_id="u", context_id="c"
    )
    elsewhere = await ScriptedPersons(store, ["М. Каратыгину"]).anonymize(
        "М. Каратыгину выдать", user_id="another", context_id="c"
    )

    assert first.text == "PERSON_1"
    assert second.text == "PERSON_1 выдать"
    assert (await store.get("u", "c", "PERSON_1")).original_value == "Младан Каратыгин"
    assert elsewhere.text == "PERSON_1 выдать"  # у другого пользователя своя нумерация
    assert (await store.get("u", "c", "PERSON_1")) != (await store.get("another", "c", "PERSON_1"))


async def test_restore_returns_the_first_writing_for_linked_mentions() -> None:
    """Цена одного маркера: подстановка знает одно значение на маркер — запись первого
    упоминания; остальные символы текста на месте."""
    store = InMemoryMappingStore()
    text = "Уважаемый Младан Каратыгин! М. Каратыгину сообщаем."
    result: AnonymizationResult = await anonymized(
        text, ["Младан Каратыгин", "М. Каратыгину"], store
    )
    restored = await MappingRestorer(store).restore(result.text, user_id="u", context_id="c")

    assert restored == "Уважаемый Младан Каратыгин! Младан Каратыгин сообщаем."


async def test_many_people_are_matched_without_full_search() -> None:
    """Тысячи персон в контексте: сокращение ищет только среди однофамильцев."""
    people = [f"Имячлен{number} Фамильев{number}" for number in range(3000)]
    index = PersonIndex(
        Marker(f"PERSON_{number + 1}", EntityType.PERSON, name, normalize_person(name))
        for number, name in enumerate(people)
    )

    assert index.find(normalize_person("Фамильев2999")) is not None
    assert index.find(normalize_person("Фамильев")) is None  # нет такого слова
    assert index.find(normalize_person("И. Фамильев17")) is not None
