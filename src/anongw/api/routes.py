"""Маршруты API: health-проверка и конвейер /v1/responses (M1 + SSE)."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from anongw.api.pipeline import (
    build_model_payload,
    collect_input_markers,
    collect_normalized_values,
    llm_answer_text,
    llm_function_calls,
)
from anongw.api.schemas import (
    FunctionCallItem,
    OutputMessage,
    OutputTextPart,
    ResponseObject,
    ResponsesApiRequest,
    Usage,
)
from anongw.contracts import UpstreamError
from anongw.mapping.context import resolve_context

router = APIRouter()


def _sse_failed_event(model: str, message: str) -> str:
    """Событие response.failed — корректное завершение потока при ошибке модели."""
    data = {
        "type": "response.failed",
        "response": {
            "id": f"resp_{uuid.uuid4().hex[:24]}",
            "object": "response",
            "created_at": int(time.time()),
            "status": "failed",
            "model": model,
            "output": [],
            "error": {"message": message, "type": "upstream_error"},
        },
    }
    return f"event: response.failed\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/v1/responses")
async def create_response(body: ResponsesApiRequest, request: Request) -> Response:
    """Сквозной конвейер (M1 + SSE):

    авторизация ключом сервиса → сбор текстов (файлы — до модели) → вывод
    context_id по значениям истории → анонимизация → внешняя модель →
    ответ с маркерами (режим Б — восстановление). При stream=true события
    Responses API ретранслируются потоком.
    """
    state = request.app.state
    settings = state.settings

    authorization = request.headers.get("authorization", "")
    if authorization != f"Bearer {settings.service_api_key}":
        return JSONResponse(
            status_code=401,
            content={"error": {"message": "Неверный ключ сервиса", "type": "authentication_error"}},
        )

    user_id = request.headers.get("x-anongw-user", "default")
    values = await collect_normalized_values(body, state.extractor, state.anonymizer)
    markers = await collect_input_markers(body, state.extractor)
    context_id = await resolve_context(state.mapping_store, user_id, values, markers)
    payload = await build_model_payload(
        body, state.extractor, state.anonymizer, user_id=user_id, context_id=context_id
    )

    restore_requested = request.headers.get("x-anongw-restore", "false").lower() == "true"

    if body.stream:
        # SSE: события ретранслируются; в режиме Б — с восстановлением маркеров
        # в delta (буфер на разделённые маркеры, лимит буфера, синтетическая
        # delta перед done — ТЗ п.7).
        if restore_requested:

            async def sse_restored() -> AsyncIterator[str]:
                from anongw.api.sse_restore import restore_sse_stream
                from anongw.restorer.stream import StreamingRestorer

                streaming = StreamingRestorer(
                    state.mapping_store,
                    user_id=user_id,
                    context_id=context_id,
                    max_buffer=settings.restore_stream_buffer_max,
                )
                try:
                    async for line in restore_sse_stream(
                        state.upstream.stream_response(payload), streaming
                    ):
                        yield line + "\n"
                except UpstreamError as exc:
                    yield _sse_failed_event(body.model, str(exc))

            return StreamingResponse(sse_restored(), media_type="text/event-stream")

        async def sse_relay() -> AsyncIterator[str]:
            # ТЗ п.7: при ошибке модели поток завершается корректно событием
            # response.failed, без обрыва соединения. Отмена клиентом
            # (CancelledError — BaseException) сюда не попадает и отменяет релей.
            try:
                async for line in state.upstream.stream_response(payload):
                    yield line + "\n"
            except UpstreamError as exc:
                yield _sse_failed_event(body.model, str(exc))

        return StreamingResponse(sse_relay(), media_type="text/event-stream")

    llm_response = await state.upstream.create_response(payload)

    # Вызовы функций из ответа модели пересылаются с сохранением id/call_id/name;
    # arguments содержат маркеры (модель видит только их).
    output_items: list[OutputMessage | FunctionCallItem] = [
        FunctionCallItem(
            id=str(item["id"]),
            type="function_call",
            call_id=str(item["call_id"]),
            name=str(item["name"]),
            arguments=str(item.get("arguments", "{}")),
            status="completed",
        )
        for item in llm_function_calls(llm_response)
    ]

    answer = llm_answer_text(llm_response)

    # Два режима (ТЗ п.3): А — маркеры сохраняются (по умолчанию);
    # Б — обратная подстановка исходных значений в разрешённые текстовые поля:
    # текст сообщения и строковые значения JSON-аргументов fc-элементов.
    # Неизвестные маркеры не восстанавливаются (Restorer передаёт их как есть).
    if restore_requested:
        from anongw.api.pipeline import restore_json

        answer = await state.restorer.restore(answer, user_id=user_id, context_id=context_id)
        for item in output_items:
            if isinstance(item, FunctionCallItem):
                item.arguments = await restore_json(
                    item.arguments,
                    lambda text: state.restorer.restore(
                        text, user_id=user_id, context_id=context_id
                    ),
                )

    if answer or not output_items:
        output_items.insert(
            0,
            OutputMessage(
                id="msg_1",
                type="message",
                role="assistant",
                status="completed",
                content=[OutputTextPart(type="output_text", text=answer)],
            ),
        )

    usage_raw = llm_response.get("usage")
    usage = Usage(**usage_raw) if isinstance(usage_raw, dict) else None
    response = ResponseObject(
        status="completed",
        model=body.model,
        output=output_items,
        usage=usage,
    )
    return JSONResponse(response.model_dump())
