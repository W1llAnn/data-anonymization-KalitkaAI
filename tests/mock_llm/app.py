"""Локальная заглушка внешней модели (неделя 2, пуш 6, Р6).

Сценарии по полю model:
  mock-model (по умолчанию) — фиксированный ответ;
  mock-echo                — отвечает присланным текстом (маркеры проходят насквозь);
  mock-echo-3              — то же, кусками по 3 символа (маркер разрезан между delta);
  mock-fc                  — цикл function calling: вызов функции, затем ответ;
  mock-fail                — HTTP 500, симуляция отказа модели (для недель 4–5).

При «stream»: true отдаёт SSE-поток событий Responses API по спецификации:
текст — delta, завершение — done с полным текстом, итоговый объект вложен в
response.completed, у каждого события sequence_number. Текст режется на куски
по 10 символов — маркер может оказаться разделённым между delta (заготовка
тестов стриминговой подстановки, недели 6–7).

Все входящие запросы (payload + заголовок авторизации) пишутся в /__recorded —
основа тестов утечек ПДн и раздельных ключей.
"""

from __future__ import annotations

import copy
import itertools
import json
import time
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

_CHUNK_SIZE = 10


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _chunks(text: str, size: int) -> list[str]:
    return [text[position : position + size] for position in range(0, len(text), size)]


def _extract_input_text(payload: dict[str, Any]) -> str:
    value = payload.get("input", "")
    if isinstance(value, str):
        return value
    for item in value:
        content = item.get("content", "")
        if isinstance(content, str):
            return content
        for part in content:
            if part.get("type") in {"input_text", "output_text"}:
                return part.get("text", "")
    return ""


def _message_item(answer: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": answer, "annotations": []}],
    }


def _has_function_call_output(payload: dict[str, Any]) -> bool:
    """В истории клиента есть результат функции — цикл замкнулся."""
    value = payload.get("input", [])
    if not isinstance(value, list):
        return False
    return any(item.get("type") == "function_call_output" for item in value)


def _fc_item() -> dict[str, Any]:
    """Тестовый вызов функции: аргументы содержат маркер (модель видит только их)."""
    return {
        "id": "fc_1",
        "type": "function_call",
        "call_id": "call_1",
        "name": "create_task",
        "arguments": '{"title": "Позвонить PERSON_1", "priority": 1}',
        "status": "completed",
    }


def _usage() -> dict[str, int]:
    return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def _response_object(
    response_id: str,
    created_at: int,
    model: str,
    status: str,
    output: list[dict[str, Any]],
    usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Объект ответа по спецификации: обязательные поля на месте."""
    return {
        "id": response_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": model,
        "output": output,
        "parallel_tool_calls": False,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "store": False,
        "temperature": None,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": None,
        "truncation": "disabled",
        "usage": usage,
        "user": None,
    }


def _draft(item: dict[str, Any]) -> dict[str, Any]:
    """Элемент в момент добавления: тексты пустые, статус in_progress."""
    draft = copy.deepcopy(item)
    draft["status"] = "in_progress"
    if draft["type"] == "message":
        for part in draft["content"]:
            part["text"] = ""
    elif draft["type"] == "function_call":
        draft["arguments"] = ""
    return draft


def create_app() -> FastAPI:
    app = FastAPI(title="mock-llm")
    recorded: list[dict[str, Any]] = []

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/responses")
    async def create_response(request: Request) -> Response:
        payload: dict[str, Any] = await request.json()
        recorded.append(
            {
                "payload": payload,
                "authorization": request.headers.get("authorization", ""),
            }
        )

        model = payload.get("model", "mock-model")
        if model == "mock-fail":
            return JSONResponse(
                status_code=500,
                content={
                    "error": {"message": "MOCK: симуляция отказа модели", "type": "server_error"}
                },
            )

        input_text = _extract_input_text(payload)
        if model == "mock-fc":
            # Цикл function calling: первый ход — вызов функции, после
            # function_call_output в истории — финальное сообщение
            output = (
                [_message_item("CYCLE_DONE")]
                if _has_function_call_output(payload)
                else [_fc_item()]
            )
        else:
            answer = input_text if model.startswith("mock-echo") else "MOCK: ответ заглушки"
            output = [_message_item(answer)]
        response_id = f"resp_mock_{uuid.uuid4().hex[:12]}"
        created_at = int(time.time())

        if payload.get("stream") is True:
            chunk_size = 3 if model == "mock-echo-3" else _CHUNK_SIZE
            return StreamingResponse(
                _event_stream(response_id, created_at, model, output, chunk_size),
                media_type="text/event-stream",
            )

        return _response_object(response_id, created_at, model, "completed", output, _usage())

    def _event_stream(
        response_id: str,
        created_at: int,
        model: str,
        output: list[dict[str, Any]],
        chunk_size: int,
    ) -> Iterator[str]:
        numbers = itertools.count()

        def sse(event: str, data: dict[str, Any]) -> str:
            return _sse(event, {**data, "sequence_number": next(numbers)})

        base = _response_object(response_id, created_at, model, "in_progress", [])
        yield sse("response.created", {"type": "response.created", "response": base})
        yield sse("response.in_progress", {"type": "response.in_progress", "response": base})
        for index, item in enumerate(output):
            item_id = item["id"]
            yield sse(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": _draft(item),
                },
            )
            if item["type"] == "message":
                for content_index, part in enumerate(item["content"]):
                    where = {
                        "item_id": item_id,
                        "output_index": index,
                        "content_index": content_index,
                    }
                    yield sse(
                        "response.content_part.added",
                        {
                            "type": "response.content_part.added",
                            **where,
                            "part": {**part, "text": ""},
                        },
                    )
                    for chunk in _chunks(part["text"], chunk_size):
                        yield sse(
                            "response.output_text.delta",
                            {"type": "response.output_text.delta", **where, "delta": chunk},
                        )
                    yield sse(
                        "response.output_text.done",
                        {"type": "response.output_text.done", **where, "text": part["text"]},
                    )
                    yield sse(
                        "response.content_part.done",
                        {"type": "response.content_part.done", **where, "part": part},
                    )
            elif item["type"] == "function_call":
                where = {"item_id": item_id, "output_index": index}
                for chunk in _chunks(item["arguments"], chunk_size):
                    yield sse(
                        "response.function_call_arguments.delta",
                        {"type": "response.function_call_arguments.delta", **where, "delta": chunk},
                    )
                yield sse(
                    "response.function_call_arguments.done",
                    {
                        "type": "response.function_call_arguments.done",
                        **where,
                        "arguments": item["arguments"],
                    },
                )
            yield sse(
                "response.output_item.done",
                {"type": "response.output_item.done", "output_index": index, "item": item},
            )
        completed = _response_object(response_id, created_at, model, "completed", output, _usage())
        yield sse("response.completed", {"type": "response.completed", "response": completed})

    @app.get("/__recorded")
    async def get_recorded() -> list[dict[str, Any]]:
        return recorded

    @app.delete("/__recorded")
    async def clear_recorded() -> dict[str, int]:
        count = len(recorded)
        recorded.clear()
        return {"cleared": count}

    return app


app = create_app()
