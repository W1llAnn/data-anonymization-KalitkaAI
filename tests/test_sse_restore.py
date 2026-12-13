"""Восстановление маркеров в SSE-потоке формата Responses API (ТЗ п.7, Р5)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest

from anongw.api.sse_restore import restore_sse_stream
from anongw.contracts import EntityType, Marker
from anongw.mapping.sqlite_store import SqliteMappingStore
from anongw.restorer.stream import StreamingRestorer

pytestmark = pytest.mark.unit

_WHERE = {"item_id": "msg_1", "output_index": 0, "content_index": 0}


def _lines(*events: tuple[str, dict]) -> list[str]:
    """События → строки SSE, как их отдаёт построчный релей."""
    lines: list[str] = []
    for name, data in events:
        lines += [f"event: {name}", "data: " + json.dumps(data, ensure_ascii=False), ""]
    return lines


def _parse(lines: list[str]) -> list[tuple[str, dict]]:
    """Строки → события по правилам SSE: имя события — последнее перед data."""
    events: list[tuple[str, dict]] = []
    name, data = "", []
    for line in lines:
        if line.startswith("event: "):
            name = line[len("event: ") :]
        elif line.startswith("data: "):
            data.append(line[len("data: ") :])
        elif line == "" and (name or data):
            events.append((name, json.loads("".join(data))))
            name, data = "", []
    if name or data:
        events.append((name, json.loads("".join(data))))
    return events


async def _run(lines: list[str], restorer: StreamingRestorer) -> list[tuple[str, dict]]:
    async def source() -> AsyncIterator[str]:
        for line in lines:
            yield line

    return _parse([line async for line in restore_sse_stream(source(), restorer)])


def _message_events(text: str, deltas: list[str]) -> list[tuple[str, dict]]:
    part = {"type": "output_text", "text": text, "annotations": []}
    item = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [part],
    }
    return [
        (
            "response.created",
            {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}},
        ),
        (
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**item, "status": "in_progress", "content": [{**part, "text": ""}]},
            },
        ),
        *[
            (
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    **_WHERE,
                    "delta": delta,
                    "sequence_number": n,
                },
            )
            for n, delta in enumerate(deltas)
        ],
        (
            "response.output_text.done",
            {"type": "response.output_text.done", **_WHERE, "text": text},
        ),
        (
            "response.content_part.done",
            {"type": "response.content_part.done", **_WHERE, "part": part},
        ),
        (
            "response.output_item.done",
            {"type": "response.output_item.done", "output_index": 0, "item": item},
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {"id": "resp_1", "status": "completed", "output": [item]},
            },
        ),
    ]


def _call_events(arguments: str, deltas: list[str]) -> list[tuple[str, dict]]:
    item = {
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "create_task",
        "arguments": arguments,
        "status": "completed",
    }
    where = {"item_id": "fc_1", "output_index": 0}
    return [
        *[
            (
                "response.function_call_arguments.delta",
                {"type": "response.function_call_arguments.delta", **where, "delta": delta},
            )
            for delta in deltas
        ],
        (
            "response.function_call_arguments.done",
            {"type": "response.function_call_arguments.done", **where, "arguments": arguments},
        ),
        (
            "response.output_item.done",
            {"type": "response.output_item.done", "output_index": 0, "item": item},
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {"id": "resp_1", "status": "completed", "output": [item]},
            },
        ),
    ]


def _deltas(events: list[tuple[str, dict]], name: str = "response.output_text.delta") -> str:
    return "".join(data["delta"] for event, data in events if event == name)


def _only(events: list[tuple[str, dict]], name: str) -> dict:
    matching = [data for event, data in events if event == name]
    assert len(matching) == 1, f"ожидается одно событие {name}, получено {len(matching)}"
    return matching[0]


@pytest.fixture
async def restorer(tmp_path) -> StreamingRestorer:
    store = SqliteMappingStore(str(tmp_path / "m.db"))
    await store.put(
        "u1", "c1", Marker("PERSON_1", EntityType.PERSON, "Ивану Петрову", "иван петров")
    )
    return StreamingRestorer(store, user_id="u1", context_id="c1")


async def test_split_marker_restored_and_event_names_kept(restorer: StreamingRestorer) -> None:
    """Маркер разрезан между delta; имена событий и их порядок — как на входе."""
    source = _message_events("Персона PERSON_1 пишет", ["Персона PER", "SON_1 пишет"])

    events = await _run(_lines(*source), restorer)

    assert [name for name, _ in events] == [name for name, _ in source]
    assert _deltas(events) == "Персона Ивану Петрову пишет"
    done = events[4][1]
    assert done["type"] == "response.output_text.done"
    assert done["text"] == "Персона Ивану Петрову пишет"
    assert done["item_id"] == "msg_1" and done["content_index"] == 0


async def test_marker_at_end_of_text_is_flushed_before_done(restorer: StreamingRestorer) -> None:
    """Маркер в самом конце текста: буфер сбрасывается синтетической delta, и она
    встаёт ДО done, не между именем события и его данными."""
    source = _message_events("Персона PERSON_1", ["Персона PERSON_", "1"])

    events = await _run(_lines(*source), restorer)

    names = [name for name, _ in events]
    # Одна синтетическая delta — перед done; имя done не подменено
    assert (
        names
        == [name for name, _ in source][:3]
        + ["response.output_text.delta"]
        + [name for name, _ in source][3:]
    )
    assert _deltas(events) == "Персона Ивану Петрову"
    synthetic = events[4][1]
    assert synthetic["type"] == "response.output_text.delta"
    assert synthetic["delta"] == "Ивану Петрову"
    assert "sequence_number" not in synthetic  # нумерацию реальных событий не ломаем
    assert synthetic["item_id"] == "msg_1" and synthetic["output_index"] == 0
    assert events[5] == ("response.output_text.done", events[5][1])
    assert events[5][1]["text"] == "Персона Ивану Петрову"


async def test_final_texts_restored_in_every_closing_event(restorer: StreamingRestorer) -> None:
    """done, content_part.done, output_item.done и вложенный response.completed."""
    text = "Персона PERSON_1 пишет"
    events = await _run(_lines(*_message_events(text, [text])), restorer)

    part_done = events[4][1]["part"]
    item_done = events[5][1]["item"]["content"][0]
    completed = events[6][1]["response"]["output"][0]["content"][0]
    assert (
        part_done["text"] == item_done["text"] == completed["text"] == "Персона Ивану Петрову пишет"
    )
    assert events[6][0] == "response.completed"
    assert events[6][1]["response"]["status"] == "completed"


async def test_function_call_arguments_restored(restorer: StreamingRestorer) -> None:
    """Аргументы вызова — отдельный текстовый поток со своим буфером."""
    arguments = '{"title": "Позвонить PERSON_1", "priority": 1}'
    source = _call_events(arguments, ['{"title": "Позвонить PERSON_', '1", "priority": 1}'])

    events = await _run(_lines(*source), restorer)

    restored = '{"title": "Позвонить Ивану Петрову", "priority": 1}'
    delta_name = "response.function_call_arguments.delta"
    assert _deltas(events, delta_name) == restored
    assert [name for name, _ in events] == [name for name, _ in source]
    assert _only(events, "response.function_call_arguments.done")["arguments"] == restored
    assert _only(events, "response.output_item.done")["item"]["arguments"] == restored
    assert _only(events, "response.completed")["response"]["output"][0]["arguments"] == restored


async def test_refusal_and_reasoning_restored(restorer: StreamingRestorer) -> None:
    where = {"item_id": "msg_1", "output_index": 0, "content_index": 0}
    reasoning_where = {"item_id": "rs_1", "output_index": 0, "summary_index": 0}
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "refusal", "refusal": "Не могу назвать PERSON_1"}],
    }
    reasoning = {
        "id": "rs_1",
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "Речь о PERSON_1"}],
        "content": [],
    }
    source = [
        (
            "response.reasoning_summary_text.delta",
            {
                "type": "response.reasoning_summary_text.delta",
                **reasoning_where,
                "delta": "Речь о PERSON",
            },
        ),
        (
            "response.reasoning_summary_text.delta",
            {"type": "response.reasoning_summary_text.delta", **reasoning_where, "delta": "_1"},
        ),
        (
            "response.reasoning_summary_text.done",
            {
                "type": "response.reasoning_summary_text.done",
                **reasoning_where,
                "text": "Речь о PERSON_1",
            },
        ),
        (
            "response.output_item.done",
            {"type": "response.output_item.done", "output_index": 0, "item": reasoning},
        ),
        (
            "response.refusal.delta",
            {"type": "response.refusal.delta", **where, "delta": "Не могу назвать PERSON_1"},
        ),
        (
            "response.refusal.done",
            {"type": "response.refusal.done", **where, "refusal": "Не могу назвать PERSON_1"},
        ),
        (
            "response.output_item.done",
            {"type": "response.output_item.done", "output_index": 1, "item": message},
        ),
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {"status": "completed", "output": [reasoning, message]},
            },
        ),
    ]

    events = await _run(_lines(*source), restorer)

    # Перед каждым done — своя синтетическая delta (хвост «PERSON_1» этого потока)
    assert [name for name, _ in events] == [
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.output_item.done",
        "response.refusal.delta",
        "response.refusal.delta",
        "response.refusal.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert _deltas(events, "response.reasoning_summary_text.delta") == "Речь о Ивану Петрову"
    assert _only(events, "response.reasoning_summary_text.done")["text"] == "Речь о Ивану Петрову"
    items_done = [data["item"] for name, data in events if name == "response.output_item.done"]
    assert items_done[0]["summary"][0]["text"] == "Речь о Ивану Петрову"
    assert _deltas(events, "response.refusal.delta") == "Не могу назвать Ивану Петрову"
    assert _only(events, "response.refusal.done")["refusal"] == "Не могу назвать Ивану Петрову"
    assert items_done[1]["content"][0]["refusal"] == "Не могу назвать Ивану Петрову"
    output = _only(events, "response.completed")["response"]["output"]
    assert output[0]["summary"][0]["text"] == "Речь о Ивану Петрову"
    assert output[1]["content"][0]["refusal"] == "Не могу назвать Ивану Петрову"


async def test_unknown_marker_stays_as_is(restorer: StreamingRestorer) -> None:
    text = "Персона PERSON_2 пишет"
    events = await _run(_lines(*_message_events(text, ["Персона PERSON_", "2 пишет"])), restorer)

    assert _deltas(events) == text
    assert _only(events, "response.output_text.done")["text"] == text


async def test_flattened_completed_without_type_still_restored(restorer: StreamingRestorer) -> None:
    """Упрощённые провайдеры кладут output в само событие и не пишут type в data."""
    item = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Персона PERSON_1"}],
    }
    source = _lines(
        ("response.output_text.delta", {"delta": "Персона PER"}),
        ("response.output_text.delta", {"delta": "SON_1"}),
        ("response.completed", {"status": "completed", "output": [item]}),
    )

    events = await _run(source, restorer)

    # done не было: удержанный хвост отдаётся до итогового объекта
    assert [name for name, _ in events] == [
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.completed",
    ]
    assert _deltas(events) == "Персона Ивану Петрову"
    assert events[-1][0] == "response.completed"
    assert events[-1][1]["output"][0]["content"][0]["text"] == "Персона Ивану Петрову"


async def test_stream_cut_without_final_event_still_delivers_tail(
    restorer: StreamingRestorer,
) -> None:
    """Поток оборвался: целиком полученный маркер не должен остаться в буфере."""

    def cut_stream(delta: str) -> list[tuple[str, dict]]:
        return [
            (
                "response.output_text.delta",
                {"type": "response.output_text.delta", **_WHERE, "delta": delta},
            )
        ]

    events = await _run(_lines(*cut_stream("Персона PERSON_1")), restorer)

    assert _deltas(events) == "Персона Ивану Петрову"
    assert events[-1][1]["item_id"] == "msg_1"  # синтетическая delta — с полями последней
    # Недописанный маркер («PER») маркером не является — уходит как есть
    assert _deltas(await _run(_lines(*cut_stream("Персона PER")), restorer)) == "Персона PER"


async def test_foreign_lines_pass_through(restorer: StreamingRestorer) -> None:
    """Комментарии, пустые строки, не-JSON и не-объект — насквозь, без потерь."""
    source = [
        ": keep-alive",
        "",
        "event: response.output_text.delta",
        "data: not json",
        "",
        "event: response.output_text.delta",
        "data: [1, 2]",
        "",
        "event: ping",
        "",
    ]

    out = [line async for line in restore_sse_stream(_aiter(source), restorer)]

    assert out == source


async def _aiter(lines: list[str]) -> AsyncIterator[str]:
    for line in lines:
        yield line
