"""Санитайзер логов: ПДн не попадают в записи (ТЗ п.9, ТЗ «Комплект сдачи»).

Защита в глубину: сервис и так не логирует содержимое запросов, но любые
сообщения — из любого логгера, включая uvicorn и сторонние библиотеки —
прогоняются через детекторы правил; найденные ПДн заменяются плейсхолдером
«[ПДн скрыто]». Чистится и текст исключения.

Маскировка стоит на фабрике записей: logging создаёт каждую запись через неё.
Фильтр на корневом логгере для этого не годится — фильтры родителя не
применяются к записям дочерних логгеров, и «anongw.mapping…» уходил в логи
немаскированным.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from anongw.anonymizer.rules import detect

_PLACEHOLDER = "[ПДн скрыто]"
# Быстрый отсев: без цифр, заглавной кириллической буквы или «@» ПДн в строке нет
_SUSPICIOUS = re.compile(r"[\d@А-ЯЁ]")


def scrub(text: str) -> str:
    """Заменяет найденные правилами ПДн (строгие форматы, адреса, имена) на плейсхолдер."""
    if not _SUSPICIOUS.search(text):
        return text
    spans = detect(text)
    if not spans:
        return text
    pieces: list[str] = []
    cursor = 0
    for span in spans:
        pieces += [text[cursor : span.start], _PLACEHOLDER]
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _scrub_record(record: logging.LogRecord) -> None:
    """Сообщение приводится к строке и чистится; текст исключения — тоже."""
    try:
        message = record.getMessage()
    except Exception:  # битые аргументы не должны ронять логирование
        return
    cleaned = scrub(message)
    if cleaned != message:
        record.msg = cleaned
        record.args = None
    error = record.exc_info[1] if record.exc_info else None
    if isinstance(error, BaseException) and error.args:
        cleaned_args = tuple(scrub(arg) if isinstance(arg, str) else arg for arg in error.args)
        if cleaned_args != error.args:
            error.args = cleaned_args


class PiiScrubber(logging.Filter):
    """Фильтр для отдельного логгера; на всё приложение — install_root_scrubber."""

    def filter(self, record: logging.LogRecord) -> bool:
        _scrub_record(record)
        return True


_SCRUBBER: PiiScrubber | None = None


def install_root_scrubber() -> PiiScrubber:
    """Включает маскировку для всех логгеров приложения (идемпотентно)."""
    global _SCRUBBER
    if _SCRUBBER is None:
        _SCRUBBER = PiiScrubber()
        original = logging.getLogRecordFactory()

        def factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
            record = original(*args, **kwargs)
            _scrub_record(record)
            return record

        logging.setLogRecordFactory(factory)
    return _SCRUBBER
