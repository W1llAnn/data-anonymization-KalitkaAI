"""SSE-релей с восстановлением маркеров (ТЗ п.7; Р5, финальный спринт).

События — формат Responses API: текст идёт delta, завершается событием done
с полным текстом, итоговый объект приходит вложенным в response.completed.
Каждый текстовый поток (текст сообщения, отказ, рассуждения, аргументы вызова
функции) восстанавливается через свой StreamingRestorer с буфером на
разделённые маркеры; перед done буфер сбрасывается дополнительной delta,
чтобы конкатенация delta совпадала с итоговым текстом (ТЗ п.7). Тексты в
done, в элементах output_item и в output завершающего объекта
восстанавливаются целиком. События без текста проходят насквозь.

Строка «event:» держится до своей «data:»: иначе синтетическая delta,
вставленная перед done, встаёт между именем события и его данными, и клиент
читает done под чужим именем.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from anongw.restorer.stream import StreamingRestorer

# вид текстового потока → поле с текстом в delta
_DELTA_TYPES: dict[str, str] = {
    "response.output_text.delta": "text",
    "response.refusal.delta": "refusal",
    "response.reasoning_summary_text.delta": "summary",
    "response.reasoning_text.delta": "reasoning",
    "response.function_call_arguments.delta": "arguments",
}
# событие done → (вид потока, поле с полным текстом)
_DONE_TYPES: dict[str, tuple[str, str]] = {
    "response.output_text.done": ("text", "text"),
    "response.refusal.done": ("refusal", "refusal"),
    "response.reasoning_summary_text.done": ("summary", "text"),
    "response.reasoning_text.done": ("reasoning", "text"),
    "response.function_call_arguments.done": ("arguments", "arguments"),
}
_FINAL_TYPES = frozenset({"response.completed", "response.incomplete", "response.failed"})
_ITEM_EVENTS = frozenset({"response.output_item.added", "response.output_item.done"})
_PART_EVENTS = frozenset({"response.content_part.added", "response.content_part.done"})
_DELTA_TYPE_BY_KIND = {kind: name for name, kind in _DELTA_TYPES.items()}


async def restore_sse_stream(
    lines: AsyncIterator[str], restorer: StreamingRestorer
) -> AsyncIterator[str]:
    """Строки SSE от внешней модели → строки для клиента с восстановленными маркерами."""
    # вид потока → (буфер, последняя delta без текста — заготовка синтетической delta)
    streams: dict[str, tuple[StreamingRestorer, dict[str, Any]]] = {}
    last_event = ""
    pending_event_line = ""
    async for line in lines:
        if line.startswith("event: "):
            last_event = line[len("event: ") :].strip()
            pending_event_line = line
            continue
        if not line.startswith("data: "):
            if pending_event_line:  # событие без данных — редкость, пропускаем как есть
                yield pending_event_line
                pending_event_line = ""
            yield line
            continue
        pending = pending_event_line
        pending_event_line = ""
        try:
            data = json.loads(line[len("data: ") :])
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            if pending:
                yield pending
            yield line
            continue

        event_type = str(data.get("type") or last_event)
        synthetic: list[str] = []
        if event_type in _DELTA_TYPES:
            kind = _DELTA_TYPES[event_type]
            held = streams.get(kind)
            if held is None:
                held = (restorer.fresh(), {})
            stream = held[0]
            # Заготовка синтетической delta: те же поля, что у последней delta
            template = {name: value for name, value in data.items() if name != "sequence_number"}
            streams[kind] = (stream, template)
            data["delta"] = await stream.feed(str(data.get("delta", "")))
        elif event_type in _DONE_TYPES:
            kind, field = _DONE_TYPES[event_type]
            # Хвост буфера — синтетической delta того же вида, до события done:
            # конкатенация delta совпадает с итоговым текстом (ТЗ п.7)
            held = streams.pop(kind, None)
            if held is not None:
                synthetic = await _flush_stream(kind, held)
            data[field] = await restorer.full_restore(str(data.get(field, "")))
        elif event_type in _FINAL_TYPES:
            # Провайдер мог прислать delta без done: удержанное отдаём до итогового объекта
            synthetic = await _flush_all(streams)
            await _restore_response(data, restorer)
        elif event_type in _ITEM_EVENTS and isinstance(data.get("item"), dict):
            await _restore_item(data["item"], restorer)
        elif event_type in _PART_EVENTS and isinstance(data.get("part"), dict):
            await _restore_part(data["part"], restorer)
        else:
            if pending:
                yield pending
            yield line
            continue
        for item in synthetic:
            yield item
        if pending:
            yield pending
        yield _sse_line(data)

    # Поток оборвался без завершающего события — удержанное всё равно отдаём
    for line in await _flush_all(streams):
        yield line
    if pending_event_line:
        yield pending_event_line


async def _flush_stream(kind: str, held: tuple[StreamingRestorer, dict[str, Any]]) -> list[str]:
    """Хвост буфера одного текстового потока — синтетическая delta с полями последней."""
    remainder = await held[0].flush()
    if not remainder:
        return []
    return _sse_event(_DELTA_TYPE_BY_KIND[kind], {**held[1], "delta": remainder})


async def _flush_all(streams: dict[str, tuple[StreamingRestorer, dict[str, Any]]]) -> list[str]:
    lines: list[str] = []
    for kind in list(streams):
        lines += await _flush_stream(kind, streams.pop(kind))
    return lines


async def _restore_response(event: dict[str, Any], restorer: StreamingRestorer) -> None:
    """Завершающее событие: объект ответа вложен в response (по спецификации)
    или лежит в самом событии (упрощённые провайдеры)."""
    response = event.get("response")
    container = response if isinstance(response, dict) else event
    output = container.get("output")
    if isinstance(output, list):
        for item in output:
            if isinstance(item, dict):
                await _restore_item(item, restorer)


async def _restore_item(item: dict[str, Any], restorer: StreamingRestorer) -> None:
    """Текстовые поля элемента ответа; прочие элементы проходят как есть."""
    kind = item.get("type")
    if kind == "message":
        for part in item.get("content") or []:
            if isinstance(part, dict):
                await _restore_part(part, restorer)
    elif kind == "function_call":
        arguments = item.get("arguments")
        if isinstance(arguments, str):
            item["arguments"] = await restorer.full_restore(arguments)
    elif kind == "reasoning":
        for part in [*(item.get("summary") or []), *(item.get("content") or [])]:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                part["text"] = await restorer.full_restore(part["text"])


async def _restore_part(part: dict[str, Any], restorer: StreamingRestorer) -> None:
    if part.get("type") == "output_text" and isinstance(part.get("text"), str):
        part["text"] = await restorer.full_restore(part["text"])
    elif part.get("type") == "refusal" and isinstance(part.get("refusal"), str):
        part["refusal"] = await restorer.full_restore(part["refusal"])


def _sse_line(data: dict[str, Any]) -> str:
    return "data: " + json.dumps(data, ensure_ascii=False)


def _sse_event(event: str, data: dict[str, Any]) -> list[str]:
    """Событие построчно: имя, данные и пустая строка-разделитель."""
    return [f"event: {event}", _sse_line(data), ""]
