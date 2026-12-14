"""Конвейер запроса: сбор текстов, анонимизация, сборка payload для модели (M1 + fc)."""

from __future__ import annotations

import copy
import json
from collections.abc import Awaitable, Callable
from typing import Any

from anongw.anonymizer.normalize import normalize_value
from anongw.anonymizer.rules import detect
from anongw.api.schemas import (
    FunctionCallInputItem,
    FunctionCallOutputItem,
    FunctionTool,
    InputFilePart,
    InputItem,
    InputTextPart,
    MessageItem,
    OutputTextPart,
    ReasoningInputItem,
    ReasoningText,
    RefusalPart,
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
    """Все тексты запроса: input (включая содержимое fc-элементов, файлы — до
    модели), instructions, описания функций и тексты схем (параметров, формата)."""
    texts: list[str] = []
    if isinstance(request.input, str):
        texts.append(request.input)
    else:
        for item in request.input:
            texts.extend(await _texts_of_item(item, extractor))
    if request.instructions:
        texts.append(request.instructions)
    for tool in request.tools or []:
        if tool.description is not None:
            texts.append(tool.description)
        texts.extend(_strings_of(tool.parameters))
    if request.text is not None:
        texts.extend(_strings_of(request.text.format))
    return texts


async def collect_normalized_values(
    request: ResponsesApiRequest,
    extractor: FileExtractor,
    anonymizer: Anonymizer | None = None,
) -> list[str]:
    """Нормализованные значения ПДн всех текстов — вход resolve_context.

    Если передан анонимизатор с детекцией (find_spans) — значения по его спанам
    (с моделью: персоны не из словаря, а из модели). Спаны считаются вне цикла
    событий: у длинного текста модель работает секунды.
    """
    values: list[str] = []
    texts = await collect_input_texts(request, extractor)
    if anonymizer is not None and hasattr(anonymizer, "find_spans"):
        for text in texts:
            for span in await anonymizer.find_spans(text):
                values.append(normalize_value(span.text, span.entity_type))
        return values
    for text in texts:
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
    id/call_id/name не трогаются (ТЗ п.6). Параметры генерации передаются как
    есть, кроме текстов схем. Описания функций и тексты их схем параметров —
    тоже промпт модели: анонимизируются, как и сообщения.
    """

    async def anon(text: str) -> str:
        return (await anonymizer.anonymize(text, user_id=user_id, context_id=context_id)).text

    payload: dict[str, Any] = {"model": request.model, "store": False, "stream": request.stream}
    payload.update(request.generation_params())
    if request.text is not None and request.text.format is not None:
        payload["text"] = {
            **payload.get("text", {}),
            "format": await _anonymized_structure(request.text.format, anon),
        }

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
        payload["tools"] = [await _anonymized_tool(tool, anon) for tool in request.tools]
    return payload


async def _anonymized_tool(
    tool: FunctionTool, anon: Callable[[str], Awaitable[str]]
) -> dict[str, Any]:
    """Определение функции: имя, strict — как есть; описание и тексты схемы
    параметров — через анонимизатор (структура схемы сохраняется)."""
    data = tool.model_dump()
    if tool.description is not None:
        data["description"] = await anon(tool.description)
    data["parameters"] = await _anonymized_structure(tool.parameters, anon)
    return data


async def _anonymized_structure(value: Any, anon: Callable[[str], Awaitable[str]]) -> Any:
    """Строки вложенной структуры (описания, примеры, enum) — через анонимизатор."""
    if isinstance(value, str):
        return await anon(value)
    if isinstance(value, list):
        return [await _anonymized_structure(element, anon) for element in value]
    if isinstance(value, dict):
        return {key: await _anonymized_structure(element, anon) for key, element in value.items()}
    return value


def _strings_of(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [text for element in value for text in _strings_of(element)]
    if isinstance(value, dict):
        return [text for element in value.values() for text in _strings_of(element)]
    return []


async def restored_response(
    llm_response: dict[str, Any], restore: Callable[[str], Awaitable[str]]
) -> dict[str, Any]:
    """Ответ внешней модели целиком, с восстановлением маркеров (режим Б).

    Элементы output, их порядок, id, статус и usage проходят как есть — терять
    нельзя ничего: второе сообщение, отказ, рассуждения. Восстанавливаются
    текст и отказ сообщения, аргументы вызова функции (с сохранением
    JSON-структуры — ТЗ п.6) и тексты рассуждений.
    """
    restored = copy.deepcopy(llm_response)
    output = restored.get("output")
    if not isinstance(output, list):
        return restored
    for item in output:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "message":
            for part in item.get("content") or []:
                if isinstance(part, dict):
                    await _restore_output_part(part, restore)
        elif kind == "function_call" and isinstance(item.get("arguments"), str):
            item["arguments"] = await restore_json(item["arguments"], restore)
        elif kind == "reasoning":
            for part in [*(item.get("summary") or []), *(item.get("content") or [])]:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    part["text"] = await restore(part["text"])
    return restored


async def _restore_output_part(
    part: dict[str, Any], restore: Callable[[str], Awaitable[str]]
) -> None:
    if part.get("type") == "output_text" and isinstance(part.get("text"), str):
        part["text"] = await restore(part["text"])
    elif part.get("type") == "refusal" and isinstance(part.get("refusal"), str):
        part["refusal"] = await restore(part["refusal"])


async def _texts_of_item(item: InputItem, extractor: FileExtractor) -> list[str]:
    if isinstance(item, FunctionCallInputItem):
        return [item.arguments]
    if isinstance(item, FunctionCallOutputItem):
        return [item.output]
    if isinstance(item, ReasoningInputItem):
        return [part.text for part in _reasoning_texts(item)]

    if isinstance(item.content, str):
        return [item.content]
    texts: list[str] = []
    for part in item.content:
        if isinstance(part, (InputTextPart, OutputTextPart)):
            texts.append(part.text)
        elif isinstance(part, RefusalPart):
            texts.append(part.refusal)
        elif isinstance(part, InputFilePart):
            uri = parse_data_uri(part.file_data)
            texts.append(await extractor.extract_text(uri.payload_b64, part.filename))
    return texts


def _reasoning_texts(item: ReasoningInputItem) -> list[ReasoningText]:
    return [*(item.summary or []), *(item.content or [])]


def _envelope(item: MessageItem) -> dict[str, Any]:
    """Сообщение с полями, с которыми оно пришло (type/id/status): прошлое
    сообщение модели клиент возвращает в том же виде."""
    data: dict[str, Any] = {"role": item.role}
    for name in ("type", "id", "status"):
        value = getattr(item, name)
        if value is not None:
            data[name] = value
    return data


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
    if isinstance(item, ReasoningInputItem):
        restored = item.model_dump(exclude_none=True)
        for part in [*(restored.get("summary") or []), *(restored.get("content") or [])]:
            part["text"] = await anon(part["text"])
        return restored

    if isinstance(item.content, str):
        return {**_envelope(item), "content": await anon(item.content)}

    parts: list[dict[str, Any]] = []
    for part in item.content:
        if isinstance(part, InputTextPart):
            parts.append({"type": "input_text", "text": await anon(part.text)})
        elif isinstance(part, OutputTextPart):
            # Часть прошлого ответа: тип сохраняем — модель ждёт output_text
            echoed: dict[str, Any] = {"type": "output_text", "text": await anon(part.text)}
            if part.annotations:
                echoed["annotations"] = part.annotations
            parts.append(echoed)
        elif isinstance(part, RefusalPart):
            parts.append({"type": "refusal", "refusal": await anon(part.refusal)})
        elif isinstance(part, InputFilePart):
            uri = parse_data_uri(part.file_data)
            text = await extractor.extract_text(uri.payload_b64, part.filename)
            parts.append({"type": "input_text", "text": await anon(text)})
    return {**_envelope(item), "content": parts}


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
