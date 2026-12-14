"""Проверки rule-детекторов строгих форматов (неделя 2, пуш 2, Р2)."""

from __future__ import annotations

import pytest

from anongw.anonymizer.normalize import normalize_phone
from anongw.anonymizer.rules import detect_strict
from anongw.anonymizer.strict import StrictRulesAnonymizer
from anongw.contracts import EntityType

pytestmark = pytest.mark.unit


def _types(text: str) -> list[EntityType]:
    return [span.entity_type for span in detect_strict(text)]


def test_phone_formats_detected() -> None:
    text = "Тел.: +7 916 253-47-81 или 8(495)123-45-67, пишите на +79162534781"
    assert _types(text) == [EntityType.PHONE] * 3


def test_email_detected() -> None:
    assert _types("Почта: Ivan.Petrov@Example.COM") == [EntityType.EMAIL]


def test_inn_valid_and_invalid() -> None:
    text = "ИНН 7830002293 и 7830002294"
    spans = [s for s in detect_strict(text) if s.entity_type == EntityType.DOC_ID]
    # Контрольная сумма отсекает второе число
    assert len(spans) == 1
    assert spans[0].text == "7830002293"


def test_order_number_not_touched() -> None:
    # «Полезные числа» без валидной контрольной суммы остаются в тексте
    assert detect_strict("Номер заказа 1234567890 от 12.10.2026") == []


@pytest.mark.parametrize(
    "hotline",
    ["8-800-123-45-67", "8 800 123-45-67", "8 (800) 123-45-67", "+7 800 123-45-67", "88001234567"],
)
def test_hotline_is_not_a_phone(hotline: str) -> None:
    # Горячая линия — публичный номер; в датасете такая ловушка не размечается (T-041)
    assert detect_strict(f"Вопросы — на горячую линию {hotline}.") == []


def test_personal_phone_next_to_hotline() -> None:
    text = "Горячая линия: 8 800 123-45-67. Мой телефон +7 913 455-52-78."
    found = [(s.entity_type, s.text) for s in detect_strict(text)]
    assert found == [(EntityType.PHONE, "+7 913 455-52-78")]


def test_snils_valid_and_invalid() -> None:
    spans = [s for s in detect_strict("СНИЛС 112-233-445 95 и 112-233-445 96") if s.text]
    valid = [s for s in spans if s.entity_type == EntityType.DOC_ID]
    assert len(valid) == 1
    assert valid[0].text == "112-233-445 95"


def test_passport_format_detected() -> None:
    assert _types("паспорт 4510 123456") == [EntityType.DOC_ID]


def test_passport_with_number_sign_span_starts_at_series() -> None:
    """Спан с «№» начинается с серии, а не с пробела перед ней (строгие спаны)."""
    text = "Паспорт 43 03 № 504786, второй 43 АА № 654321"
    spans = [s.text for s in detect_strict(text) if s.entity_type == EntityType.DOC_ID]
    assert spans == ["43 03 № 504786", "43 АА № 654321"]


def test_document_type_word_stays_outside_the_span() -> None:
    """Тип документа — не часть номера: спан начинается с серии. «ТС» в «серия ТС 67» —
    часть обозначения серии и остаётся в спане."""
    text = "ПТС 43 АА № 654321, СТС 66 АА № 123456; серия ТС 67 №836488"
    spans = [s.text for s in detect_strict(text) if s.entity_type == EntityType.DOC_ID]

    assert spans == ["43 АА № 654321", "66 АА № 123456", "ТС 67 №836488"]


def test_email_wins_over_embedded_phone() -> None:
    # «+7900...» внутри email-адреса относится к адресу, а не к телефону
    spans = detect_strict("пишите на user+79001234567@example.com")
    assert [s.entity_type for s in spans] == [EntityType.EMAIL]


def test_normalize_phone_8_to_7() -> None:
    assert normalize_phone("+7 916 253-47-81") == "79162534781"
    assert normalize_phone("8 (916) 253 47 81") == "79162534781"


async def test_strict_anonymizer_repeats_get_same_marker() -> None:
    anonymizer = StrictRulesAnonymizer()
    text = "Тел. +7 916 253-47-81, дублирую: 8 (916) 253-47-81, почта ivan@example.com"
    result = await anonymizer.anonymize(text, user_id="u1", context_id="c1")

    assert result.text == "Тел. PHONE_1, дублирую: PHONE_1, почта EMAIL_1"
    assert [m.marker for m in result.markers] == ["PHONE_1", "EMAIL_1"]
    assert result.markers[0].normalized_value == "79162534781"


async def test_strict_anonymizer_numbering_per_type() -> None:
    anonymizer = StrictRulesAnonymizer()
    result = await anonymizer.anonymize(
        "a@ex.com, b@ex.com, +7 900 111-11-11", user_id="u1", context_id="c1"
    )
    assert result.text == "EMAIL_1, EMAIL_2, PHONE_1"


async def test_strict_anonymizer_keeps_text_outside_spans() -> None:
    anonymizer = StrictRulesAnonymizer()
    text = "Заказ №1234567890 принят; тел. +7 916 253-47-81"
    result = await anonymizer.anonymize(text, user_id="u1", context_id="c1")
    assert "Заказ №1234567890 принят;" in result.text
    assert "PHONE_1" in result.text
