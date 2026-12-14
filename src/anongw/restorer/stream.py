"""Восстановление маркеров в потоке delta (ТЗ п.7; Р5, финальный спринт).

Маркер может быть разделён между событиями («PER» + «SON_1»): feed держит
в буфере хвост, который является префиксом маркера, и отдаёт только безопасную
часть. Буфер ограничен (ANONGW_RESTORE_STREAM_BUFFER_MAX): при переполнении —
аварийный сброс всего буфера через обычное восстановление. Неизвестные маркеры
не восстанавливаются, как и вне потока.
"""

from __future__ import annotations

import copy
import re

from anongw.contracts import MappingStore
from anongw.restorer.service import MappingRestorer

# Префикс маркера: имя типа целиком или его начало, необязательное «_», цифры
_PARTIAL_MARKER = re.compile(
    r"(?:P(?:E(?:R(?:S(?:O(?:N)?)?)?)?)?|P(?:H(?:O(?:N(?:E)?)?)?)?|"
    r"E(?:M(?:A(?:I(?:L)?)?)?)?|A(?:D(?:D(?:R(?:E(?:S(?:S)?)?)?)?)?)?|"
    r"D(?:O(?:C(?:_(?:I(?:D)?)?)?)?)?)_?\d{0,9}\Z"
)
_MAX_HOLD = 24  # «ADDRESS_» + 9 цифр с запасом


class StreamingRestorer:
    """feed(delta) → безопасная часть; flush() → остаток в конце потока."""

    def __init__(
        self,
        store: MappingStore,
        *,
        user_id: str,
        context_id: str,
        max_buffer: int = 1024,
    ) -> None:
        self._restorer = MappingRestorer(store)
        self._user_id = user_id
        self._context_id = context_id
        self._max_buffer = max_buffer
        self._pending = ""

    def fresh(self) -> StreamingRestorer:
        """Пустой буфер для отдельного текстового потока того же запроса
        (в ответе их несколько: текст сообщения, аргументы вызова, рассуждения)."""
        clone = copy.copy(self)
        clone._pending = ""
        return clone

    async def full_restore(self, text: str) -> str:
        """Восстановление полного текста (для output_text.done / response.completed)."""
        return await self._restorer.restore(
            text, user_id=self._user_id, context_id=self._context_id
        )

    async def feed(self, delta: str) -> str:
        self._pending += delta

        if len(self._pending) > self._max_buffer:
            # Аварийный сброс: отдаём весь буфер, восстановив полные маркеры
            emitted = await self.full_restore(self._pending)
            self._pending = ""
            return emitted

        hold = self._hold_back_len(self._pending)
        if hold:
            safe, self._pending = self._pending[:-hold], self._pending[-hold:]
        else:
            safe, self._pending = self._pending, ""
        return await self.full_restore(safe)

    async def flush(self) -> str:
        emitted = await self.full_restore(self._pending)
        self._pending = ""
        return emitted

    @staticmethod
    def _hold_back_len(buffer: str) -> int:
        """Хвост буфера, который может стать началом маркера, держим до следующей delta."""
        for length in range(min(len(buffer), _MAX_HOLD), 0, -1):
            if _PARTIAL_MARKER.fullmatch(buffer[-length:]):
                return length
        return 0
