"""Санитайзер логов: ПДн не попадают в записи (ТЗ п.9, ТЗ «Комплект сдачи»).

Защита в глубину: сервис и так не логирует содержимое запросов, но любые
будущие сообщения прогоняются через детекторы строгих форматов — найденные
ПДн заменяются плейсхолдером «[ПДн скрыто]». Фильтр ставится на root-логгер
при старте приложения (покрывает uvicorn и все дочерние логгеры).
"""

from __future__ import annotations

import logging

from anongw.anonymizer.rules import detect_strict

_PLACEHOLDER = "[ПДн скрыто]"


def scrub(text: str) -> str:
    """Заменяет найденные ПДн строгих форматов на плейсхолдер (справа налево)."""
    result = text
    for span in sorted(detect_strict(text), key=lambda s: s.start, reverse=True):
        result = result[: span.start] + _PLACEHOLDER + result[span.end :]
    return result


class PiiScrubber(logging.Filter):
    """logging.Filter: сообщение форматируется и чистится до записи."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # битые аргументы не должны ронять логирование
            return True
        if message != (cleaned := scrub(message)):
            record.msg = cleaned
            record.args = None
        return True


_SCRUBBER: PiiScrubber | None = None


def install_root_scrubber() -> PiiScrubber:
    """Ставит санитайзер на root-логгер (идемпотентно, один экземпляр)."""
    global _SCRUBBER
    if _SCRUBBER is None:
        _SCRUBBER = PiiScrubber()
    root = logging.getLogger()
    if _SCRUBBER not in root.filters:
        root.addFilter(_SCRUBBER)
    return _SCRUBBER
