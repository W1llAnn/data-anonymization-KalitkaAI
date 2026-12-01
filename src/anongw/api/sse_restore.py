"""SSE-релей с восстановлением маркеров (ТЗ п.7; Р5, финальный спринт).

delta восстанавливаются через StreamingRestorer (буфер на разделённые маркеры);
перед output_text.done буфер сбрасывается дополнительной синтетической delta,
чтобы конкатенация delta совпадала с итоговым текстом; текст в done и
output в response.completed восстанавливаются целиком. События без текста
проходят насквозь.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from anongw.restorer.stream import StreamingRestorer


async def restore_sse_stream(
    lines: AsyncIterator[str], restorer: StreamingRestorer
) -> AsyncIterator[str]:
    last_event = ""
    async for line in lines:
        if line.startswith("event: "):
            last_event = line[len("event: ") :].strip()
            yield line
            continue
        if not line.startswith("data: "):
            yield line
            continue
        try:
            data = json.loads(line[len("data: ") :])
        except json.JSONDecodeError:
            yield line
            continue

        event_type = data.get("type")
        if event_type == "response.output_text.delta":
            data["delta"] = await restorer.feed(str(data.get("delta", "")))
            yield _sse_line(data)
        elif event_type == "response.output_text.done":
            # Хвост буфера — синтетической delta с тем же именем события,
            # чтобы delta-конкатенация совпала с итоговым текстом (ТЗ п.7)
            remainder = await restorer.flush()
            if remainder:
                yield f"event: {last_event or event_type}\ndata: " + json.dumps(
                    {"type": "response.output_text.delta", "delta": remainder},
                    ensure_ascii=False,
                )
                yield ""  # пустая строка: синтетическая delta — отдельное событие SSE
            data["text"] = await restorer.full_restore(str(data.get("text", "")))
            yield _sse_line(data)
        elif event_type == "response.completed" or last_event == "response.completed":
            # У некоторых API в data.completed нет поля type — смотрим и имя события
            await _restore_message_items(data, restorer)
            yield _sse_line(data)
        elif last_event == "response.output_item.added" and data.get("item"):
            # Превью сообщения в added тоже показывается клиенту — восстанавливаем
            await _restore_message_items(data, restorer)
            yield _sse_line(data)
        else:
            yield line


async def _restore_message_items(container: dict[str, Any], restorer: StreamingRestorer) -> None:
    """Восстанавливает тексты message-элементов; container — ответ с output
    или само сообщение (item в added)."""
    items = container.get("output") or ([container] if container.get("type") == "message" else [])
    for item in items:
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "output_text":
                part["text"] = await restorer.full_restore(str(part.get("text", "")))


def _sse_line(data: dict[str, Any]) -> str:
    return "data: " + json.dumps(data, ensure_ascii=False)
