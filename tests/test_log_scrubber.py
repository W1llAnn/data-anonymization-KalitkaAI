"""ПДн не проходят в логи ни с какого логгера (ТЗ п.9; T-014).

Фильтр на корневом логгере не действует на дочерние: их записи идут мимо его
фильтров. Маскировка стоит на фабрике записей — через неё создаётся каждая.
"""

from __future__ import annotations

import logging

import pytest

from anongw.logging_sanitizer import install_root_scrubber, scrub

pytestmark = pytest.mark.unit

_PHONE = "+7 916 253-47-81"
_PLACEHOLDER = "[ПДн скрыто]"


@pytest.fixture
def scrubber() -> None:
    install_root_scrubber()


def test_scrub_covers_strict_formats_addresses_and_names() -> None:
    assert scrub(f"Тел. {_PHONE}, ivan@example.com, паспорт 4510 123456") == (
        f"Тел. {_PLACEHOLDER}, {_PLACEHOLDER}, паспорт {_PLACEHOLDER}"
    )
    assert scrub("Проживает: г. Тверь, ул. Мира, д. 7") == f"Проживает: {_PLACEHOLDER}"
    assert scrub("Заявление подал Иван Петров") == f"Заявление подал {_PLACEHOLDER}"


def test_scrub_keeps_clean_lines_as_is() -> None:
    for line in (
        "TTL-очистка: удалено записей — 1",
        "Application startup complete",
        "Удалено 3 записи, осталось 5",
        "Вера в лучшее и любовь к делу",
    ):
        assert scrub(line) == line


def test_scrubbing_survives_child_and_foreign_loggers(caplog: pytest.LogCaptureFixture) -> None:
    install_root_scrubber()

    class _Capture(logging.Handler):
        """Свой обработчик — как у uvicorn: записи не пробрасываются в корневой логгер."""

        def __init__(self) -> None:
            super().__init__(level=logging.DEBUG)
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.records.append(record)

    isolated = logging.Logger("third_party.no_propagate")  # не зарегистрирован в менеджере
    capture = _Capture()
    isolated.addHandler(capture)

    with caplog.at_level(logging.DEBUG):
        logging.getLogger("anongw.mapping").warning("Ошибка для %s", _PHONE)
        logging.getLogger("anongw.mapping").getChild("sqlite").info("Письмо Ивану Петрову")
        isolated.info("Тел. %s", _PHONE)
        logging.getLogger("third_party.lib").error("Паспорт 4510 123456")

    assert _PHONE not in caplog.text + capture.records[0].getMessage()
    assert "4510 123456" not in caplog.text
    assert "Ивану Петрову" not in caplog.text
    assert caplog.text.count(_PLACEHOLDER) == 3
    # Сообщение с аргументами отформатировано, а не потеряно
    assert "Ошибка для [ПДн скрыто]" in caplog.text
    assert capture.records[0].getMessage() == "Тел. [ПДн скрыто]"


def test_exception_text_is_scrubbed(caplog: pytest.LogCaptureFixture) -> None:
    install_root_scrubber()

    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError):
        try:
            raise RuntimeError(f"Сбой на телефоне {_PHONE}")
        except RuntimeError as error:
            logging.getLogger("anongw.anything").exception("обработка запроса")
            raise error

    assert _PHONE not in caplog.text
    assert f"Сбой на телефоне {_PLACEHOLDER}" in caplog.text


def test_install_is_idempotent_and_keeps_record_fields(caplog: pytest.LogCaptureFixture) -> None:
    first = install_root_scrubber()
    second = install_root_scrubber()
    assert first is second

    with caplog.at_level(logging.INFO):
        logging.getLogger("anongw.check").info("статус: %s, код %d", "ok", 7)

    record = caplog.records[-1]
    assert caplog.messages[-1] == "статус: ok, код 7"
    assert (record.name, record.levelname, record.funcName) == (
        "anongw.check",
        "INFO",
        "test_install_is_idempotent_and_keeps_record_fields",
    )
