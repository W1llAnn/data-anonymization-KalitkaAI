"""Анонимизатор с хранилищем соответствий (Р5) и гибрид на его основе (Р2).

PersistentAnonymizer: только правила. HybridAnonymizer (hybrid.py) переопределяет
_spans, добавляя находки модели. Оба: сквозная нумерация маркеров в контексте,
пары «маркер → значение» переживают запрос — на них работает подстановка.
"""

from __future__ import annotations

from anongw.anonymizer.normalize import normalize_value
from anongw.anonymizer.rules import detect
from anongw.contracts import AnonymizationResult, EntityType, Marker, Span
from anongw.mapping.context import MarkerNumberingStore


class PersistentAnonymizer:
    """Правила (строгие форматы + адреса + словарь имён) + хранилище."""

    def __init__(self, store: MarkerNumberingStore) -> None:
        self._store = store

    def _spans(self, text: str) -> list[Span]:
        return detect(text)

    def spans(self, text: str) -> list[Span]:
        """Публичный доступ к спанам — вход resolve_context (консистентность)."""
        return self._spans(text)

    async def anonymize(self, text: str, *, user_id: str, context_id: str) -> AnonymizationResult:
        spans = self._spans(text)
        replacements: list[tuple[int, int, Marker]] = []
        created: dict[str, Marker] = {}

        for span in spans:
            normalized = normalize_value(span.text, span.entity_type)
            marker = await self._store.get_by_value(user_id, context_id, normalized)
            if marker is None:
                marker = await self._find_containing(
                    user_id, context_id, normalized, span.entity_type
                )
            if marker is None:
                number = await self._store.next_marker_number(
                    user_id, context_id, str(span.entity_type.value)
                )
                marker = Marker(
                    marker=f"{span.entity_type.value}_{number}",
                    entity_type=span.entity_type,
                    original_value=span.text,
                    normalized_value=normalized,
                )
                await self._store.put(user_id, context_id, marker)
                created[normalized] = marker
            replacements.append((span.start, span.end, marker))

        result = text
        for start, end, marker in sorted(replacements, reverse=True):
            result = result[:start] + marker.marker + result[end:]

        return AnonymizationResult(result, tuple(created.values()))

    async def _find_containing(
        self,
        user_id: str,
        context_id: str,
        normalized: str,
        entity_type: EntityType | None = None,
    ) -> Marker | None:
        """Частичный повтор: модельный спан содержит (или содержится в) известном
        значении контекста — переиспользуем его маркер (ТЗ п.1, консистентность).

        ТОЛЬКО для PERSON: разные адреса содержат один и тот же город
        («г. Смоленск» ⊂ «г. Смоленск, ул. Кирова…») — это РАЗНЫЕ адреса,
        схлопывать их в один маркер нельзя (нашлось на реальном ДКП, пуш 14→16).

        Пример: подпись «Медведев Д.А. + Курдин С.М.» одним спаном содержит
        уже известное «медведев дмитрий алексеевич» → тот же PERSON_1.
        """
        if entity_type is not None and str(entity_type) != "PERSON":
            return None
        for marker in await self._store.list_context(user_id, context_id):
            if str(marker.entity_type) != str(entity_type):
                continue
            known = marker.normalized_value
            if not known:
                continue
            if known in normalized or normalized in known:
                return marker
        return None
