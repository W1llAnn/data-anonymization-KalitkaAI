"""Конвейер запроса: сбор текстов, анонимизация, сборка payload для модели (M1 + fc)."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from typing import Any

from anongw.anonymizer.normalize import normalize_value
from anongw.anonymizer.rules import detect
from anongw.api.schemas import (
    FunctionCallInputItem,
    FunctionCallOutputItem,
    InputFilePart,
    InputItem,
    InputTextPart,
    ResponsesApiRequest,
)
from anongw.contracts import Anonymizer, FileExtractor
from anongw.files.datauri import parse_data_uri
from anongw.restorer.service import MARKER_RE


async def collect_input_markers(
    request: ResponsesApiRequest, extractor: FileExtractor
) -> list[str]:
    """Маркеры из истории клиента (restore/режим А) — сигнал контекста наравне со значениями."""
    markers: set[str] = set()
    for text in await collect_input_texts(request, extractor):
        markers.update(match.group(0) for match in MARKER_RE.finditer(text))
    return sorted(markers)


async def collect_input_texts(request: ResponsesApiRequest, extractor: FileExtractor) -> list[str]:
    """Все тексты запроса, включая содержимое fc-элементов (файлы — до модели)."""
    texts: list[str] = []
    if isinstance(request.input, str):
        texts.append(request.input)
    else:
        for item in request.input:
            texts.extend(await _texts_of_item(item, extractor))
    if request.instructions:
        texts.append(request.instructions)
    return texts


async def collect_normalized_values(
    request: ResponsesApiRequest,
    extractor: FileExtractor,
    anonymizer: Anonymizer | None = None,
) -> list[str]:
    """Нормализованные значения ПДн всех текстов — вход resolve_context.

    Если передан активный анонимайзер — значения по его спанам (в проде это
    гибрид с моделью: персоны не из словаря, а из модели).
    """
    if anonymizer is not None and hasattr(anonymizer, "spans"):
        values: list[str] = []
        for text in await collect_input_texts(request, extractor):
            for span in anonymizer.spans(text):
                values.append(normalize_value(span.text, span.entity_type))
        return values
    values = []
    for text in await collect_input_texts(request, extractor):
        for span in detect(text):
            values.append(normalize_value(span.text, span.entity_type))
    return values


async def build_model_payload(
    request: ResponsesApiRequest,
    extractor: FileExtractor,
    anonymizer: Anonymizer,
    *,
    user_id: str,
    context_id: str,
) -> dict[str, Any]:
    """Готовый payload для внешней модели: только маркеры, без исходных текстов.

    input_file превращается в input_text с извлечённым текстом — файл наружу
    не уходит. fc-элементы: arguments анонимизируются с сохранением JSON-структуры,
    id/call_id/name не трогаются (ТЗ п.6).
    """

    async def anon(text: str) -> str:
        return (await anonymizer.anonymize(text, user_id=user_id, context_id=context_id)).text

    payload: dict[str, Any] = {"model": request.model, "store": False, "stream": request.stream}

    if request.instructions:
        payload["instructions"] = await anon(request.instructions)

    if isinstance(request.input, str):
        payload["input"] = await anon(request.input)
    else:
        items: list[dict[str, Any]] = []
        for item in request.input:
            items.append(await _anonymized_item(item, extractor, anon))
        payload["input"] = items

    if request.tools:
        payload["tools"] = [tool.model_dump() for tool in request.tools]
    return payload


def llm_answer_text(llm_response: dict[str, Any]) -> str:
    """Текст ответа внешней модели — первый output_text из message-элементов."""
    for item in llm_response.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "output_text":
                return str(part.get("text", ""))
    return ""


def llm_function_calls(llm_response: dict[str, Any]) -> list[dict[str, Any]]:
    """Вызовы функций в ответе модели — пересылаются с сохранением id/call_id."""
    return [item for item in llm_response.get("output", []) if item.get("type") == "function_call"]


async def _texts_of_item(item: InputItem, extractor: FileExtractor) -> list[str]:
    if isinstance(item, FunctionCallInputItem):
        return [item.arguments]
    if isinstance(item, FunctionCallOutputItem):
        return [item.output]

    if isinstance(item.content, str):
        return [item.content]
    texts: list[str] = []
    for part in item.content:
        if isinstance(part, InputTextPart):
            texts.append(part.text)
        elif isinstance(part, InputFilePart):
            uri = parse_data_uri(part.file_data)
            texts.append(await extractor.extract_text(uri.payload_b64, part.filename))
    return texts


async def _anonymized_item(
    item: InputItem, extractor: FileExtractor, anon: Callable[[str], Awaitable[str]]
) -> dict[str, Any]:
    if isinstance(item, FunctionCallInputItem):
        return {
            "type": "function_call",
            "id": item.id,
            "call_id": item.call_id,
            "name": item.name,
            "arguments": await _anonymize_json(item.arguments, anon),
            "status": item.status or "completed",
        }
    if isinstance(item, FunctionCallOutputItem):
        return {
            "type": "function_call_output",
            "call_id": item.call_id,
            "output": await anon(item.output),
        }

    if isinstance(item.content, str):
        return {"role": item.role, "content": await anon(item.content)}

    parts: list[dict[str, Any]] = []
    for part in item.content:
        if isinstance(part, InputTextPart):
            parts.append({"type": "input_text", "text": await anon(part.text)})
        elif isinstance(part, InputFilePart):
            uri = parse_data_uri(part.file_data)
            text = await extractor.extract_text(uri.payload_b64, part.filename)
            parts.append({"type": "input_text", "text": await anon(text)})
    return {"role": item.role, "content": parts}


async def _anonymize_json(arguments: str, anon: Callable[[str], Awaitable[str]]) -> str:
    """Анонимизация аргументов вызова с сохранением JSON-структуры (ТЗ п.6).

    Строковые значения обрабатываются рекурсивно; не-JSON аргументы — как
    обычная строка.
    """
    try:
        data = json.loads(arguments)
    except (json.JSONDecodeError, TypeError):
        return await anon(arguments)
    if not isinstance(data, (dict, list)):
        return await anon(arguments)
    return json.dumps(await _walk(data, anon), ensure_ascii=False)


async def _walk(value: Any, anon: Callable[[str], Awaitable[str]]) -> Any:
    if isinstance(value, str):
        return await anon(value)
    if isinstance(value, list):
        return [await _walk(element, anon) for element in value]
    if isinstance(value, dict):
        return {key: await _walk(element, anon) for key, element in value.items()}
    return value


async def restore_json(
    arguments: str,
    restore: Callable[[str], Awaitable[str]],
) -> str:
    """Восстановление маркеров в JSON-аргументах (режим Б) — структура сохраняется."""
    try:
        data = json.loads(arguments)
    except (json.JSONDecodeError, TypeError):
        return await restore(arguments)
    if not isinstance(data, (dict, list)):
        return await restore(arguments)
    return json.dumps(await _walk(data, restore), ensure_ascii=False)
