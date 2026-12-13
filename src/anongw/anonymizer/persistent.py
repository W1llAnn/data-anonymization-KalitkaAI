"""Анонимизатор с хранилищем соответствий (Р5) и гибрид на его основе (Р2).

PersistentAnonymizer: только правила. HybridAnonymizer (hybrid.py) переопределяет
_spans, добавляя находки модели. Оба: сквозная нумерация маркеров в контексте,
пары «маркер → значение» переживают запрос — на них работает подстановка.
"""

from __future__ import annotations

import asyncio
import threading

from anongw.anonymizer.normalize import normalize_value
from anongw.anonymizer.rules import detect
from anongw.contracts import AnonymizationResult, EntityType, Marker, Span
from anongw.mapping.context import MarkerNumberingStore


class PersistentAnonymizer:
    """Правила (строгие форматы + адреса + словарь имён) + хранилище."""

    def __init__(self, store: MarkerNumberingStore) -> None:
        self._store = store
        # Детекция выполняется вне цикла событий (find_spans), и запросы приходят
        # одновременно — правила, словари и модель общие, одна детекция в момент времени
        self._detect_lock = threading.Lock()

    def _spans(self, text: str) -> list[Span]:
        with self._detect_lock:
            return detect(text)

    def spans(self, text: str) -> list[Span]:
        """Публичный доступ к спанам — вход resolve_context (консистентность)."""
        return self._spans(text)

    async def find_spans(self, text: str) -> list[Span]:
        """Спаны вне цикла событий: с моделью детекция идёт секунды, и всё это время
        цикл должен обслуживать другие запросы (health, короткие тексты)."""
        return await asyncio.to_thread(self._spans, text)

    async def anonymize(self, text: str, *, user_id: str, context_id: str) -> AnonymizationResult:
        spans = await self.find_spans(text)
        normalized = [normalize_value(span.text, span.entity_type) for span in spans]
        # Три обращения к хранилищу на текст вместо четырёх на каждое значение:
        # известные маркеры, старт нумерации, пакетная запись
        known = await self._store.get_by_values(user_id, context_id, normalized)
        kinds = sorted({str(span.entity_type.value) for span in spans})
        numbers = await self._store.max_marker_numbers(user_id, context_id, kinds)
        persons: list[Marker] | None = None  # маркеры персон контекста — если понадобятся

        replacements: list[tuple[int, int, Marker]] = []
        created: dict[str, Marker] = {}
        fresh: list[Marker] = []
        for span, value in zip(spans, normalized, strict=True):
            marker = known.get(value)
            if marker is None and span.entity_type == EntityType.PERSON:
                if persons is None:
                    persons = await self._store.list_context(user_id, context_id)
                marker = self._find_containing(persons, value)
            if marker is None:
                kind = str(span.entity_type.value)
                numbers[kind] = numbers.get(kind, 0) + 1
                marker = Marker(
                    marker=f"{kind}_{numbers[kind]}",
                    entity_type=span.entity_type,
                    original_value=span.text,
                    normalized_value=value,
                )
                known[value] = marker  # повтор в том же тексте — тот же маркер
                created[value] = marker
                fresh.append(marker)
            replacements.append((span.start, span.end, marker))
        await self._store.put_many(user_id, context_id, fresh)

        # Спаны слева направо и не пересекаются — собираем текст за один проход
        pieces: list[str] = []
        cursor = 0
        for start, end, marker in replacements:
            pieces += [text[cursor:start], marker.marker]
            cursor = end
        pieces.append(text[cursor:])

        return AnonymizationResult("".join(pieces), tuple(created.values()))

    @staticmethod
    def _find_containing(persons: list[Marker], normalized: str) -> Marker | None:
        """Частичный повтор: значение содержит (или содержится в) известном
        значении персон контекста — переиспользуем его маркер (ТЗ п.1, консистентность).

        ТОЛЬКО для PERSON: разные адреса содержат один и тот же город
        («г. Смоленск» ⊂ «г. Смоленск, ул. Кирова…») — это РАЗНЫЕ адреса,
        схлопывать их в один маркер нельзя (нашлось на реальном ДКП, пуш 14→16).

        Пример: подпись «Медведев Д.А. + Курдин С.М.» одним спаном содержит
        уже известное «медведев дмитрий алексеевич» → тот же PERSON_1.
        """
        for marker in persons:
            if str(marker.entity_type) != "PERSON":
                continue
            known_value = marker.normalized_value
            if known_value and (known_value in normalized or normalized in known_value):
                return marker
        return None
