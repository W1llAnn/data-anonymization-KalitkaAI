"""Единый формат понятных ошибок (недели 2–3, Р1/Р4).

Любой отказ до модели — 400 с человеческим сообщением: технические тексты
Pydantic (discriminator, literal_error, extra_forbidden) переводятся на
понятный язык по правилам ниже. Матрица: docs/compatibility_matrix.md.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from anongw.contracts import UnsupportedInputError, UpstreamError

_PART_TAG_RE = re.compile(r"Input tag '([A-Za-z_0-9]+)'")
_KNOWN_PARTS = ("input_text", "input_file", "output_text", "refusal")
# тип элемента input → член объединения, который его описывает
_ITEMS_BY_TYPE = {
    "message": "MessageItem",
    "function_call": "FunctionCallInputItem",
    "function_call_output": "FunctionCallOutputItem",
    "reasoning": "ReasoningInputItem",
}


def _humanize_message(error: dict, loc: tuple) -> str | None:
    """Техническое сообщение Pydantic → понятное объяснение отказа.

    None — шум проверки объединения («не подошёл другой тип»): показывается,
    только если конкретнее сказать нечего.
    """
    message = str(error.get("msg", ""))
    error_type = str(error.get("type", ""))
    field = str(loc[-1]) if loc else ""
    path = [str(item) for item in loc]

    if error_type == "extra_forbidden":
        return f"Поле «{field}» вне проверенного профиля API и отклонено до обращения к модели"

    if error_type == "model_type":
        return None  # «не подошёл другой тип» — показываем, только если конкретнее нечего

    if "tools" in path and error_type == "literal_error":
        return f"Тип инструмента «{error.get('input')}» не поддерживается: только function"

    tag_match = _PART_TAG_RE.search(message)
    if tag_match and tag_match.group(1) not in _KNOWN_PARTS:
        supported = ", ".join(_KNOWN_PARTS)
        return f"Тип части «{tag_match.group(1)}» не поддерживается: разрешены {supported}"

    if field == "store" or "Input should be False" in message:
        return (
            "store=true не поддерживается: сервис не хранит состояние "
            "(история диалога передаётся явно в input)"
        )

    return message or None


@dataclass
class _Problem:
    """Одна ошибка валидации: путь без технических подписей и член объединения."""

    error: dict
    path: tuple  # без body, подписей схемы (list[union[…]], str) и имени члена объединения
    member: str | None = None  # член объединения элементов input (MessageItem, …)
    index: int | None = None  # номер элемента input
    noise: bool = False  # ветвь объединения, к которой запрос заведомо не относится


def _is_schema_label(part: object) -> bool:
    return isinstance(part, str) and (part.startswith(("list[", "union[")) or part == "str")


def _split(error: dict) -> _Problem:
    raw = list(error["loc"])
    loc = [item for item in raw if item != "body" and not _is_schema_label(item)]
    member: str | None = None
    index: int | None = None
    if "input" in loc:
        position = loc.index("input")
        tail = loc[position + 1 :]
        if len(tail) > 1 and isinstance(tail[0], int) and isinstance(tail[1], str):
            if tail[1][:1].isupper():  # имя класса-члена объединения
                index, member = tail[0], tail[1]
                loc = [*loc[: position + 1], tail[0], *tail[2:]]
    # Ветвь «строка» объединения str | list[…] (input, content): подпись схемы
    # «str» в конце пути — запрос к этой ветви не относится
    noise = raw[-1:] == ["str"]
    return _Problem(error, tuple(loc), member, index, noise)


def _explain(errors: Sequence[dict]) -> list[str]:
    """Ошибки Pydantic → сообщения с путём поля, без дублей.

    Элемент input проверяется против нескольких типов сразу (сообщение, вызов
    функции, …), и Pydantic выдаёт ошибки каждого. Клиенту объясняется один —
    тот, чей тип он прислал; тип вне профиля — одной фразой.
    """
    specific: list[str] = []
    noise: list[str] = []
    groups: dict[int, list[_Problem]] = {}
    for error in errors:
        problem = _split(error)
        if problem.member is not None:
            assert problem.index is not None
            groups.setdefault(problem.index, []).append(problem)
            continue
        message = _humanize_message(error, problem.path)
        text = f"{'.'.join(str(item) for item in problem.path)}: {message or error.get('msg', '')}"
        (specific if message is not None and not problem.noise else noise).append(text)

    for index in sorted(groups):
        group = groups[index]
        item_type = next(
            (
                problem.error["input"]
                for problem in group
                if problem.path[-1] == "type"
                and problem.error.get("type") == "literal_error"
                and isinstance(problem.error.get("input"), str)
            ),
            None,
        )
        if item_type is not None and item_type not in _ITEMS_BY_TYPE:
            supported = ", ".join(_ITEMS_BY_TYPE)
            specific.append(
                f"input.{index}: Элемент input с типом «{item_type}» не поддерживается: "
                f"разрешены {supported}"
            )
            continue
        member = _matching_member(group, item_type)
        for problem in group:
            if problem.member != member:
                continue
            message = _humanize_message(problem.error, problem.path)
            path = ".".join(str(item) for item in problem.path)
            specific.append(f"{path}: {message or problem.error.get('msg', '')}")

    return list(dict.fromkeys(specific or noise))


def _matching_member(group: list[_Problem], item_type: str | None) -> str:
    """Член объединения, описывающий присланный тип; без поля type — единственный,
    для которого оно необязательное (сообщение)."""
    expected = _ITEMS_BY_TYPE.get(item_type or "")
    members = {problem.member for problem in group}
    if expected in members:
        return str(expected)
    without_type = next((problem.member for problem in group if problem.path[-1] != "type"), None)
    if without_type in members:
        return str(without_type)
    return str(min(members, key=lambda name: sum(problem.member == name for problem in group)))


def register_error_handlers(app: FastAPI) -> None:
    """Ошибки схемы и неподдерживаемый ввод → 400; модель → 502; ничего не уходит наружу."""

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        parts = _explain(exc.errors())
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": f"Некорректный запрос: {'; '.join(parts)}",
                    "type": "invalid_request_error",
                }
            },
        )

    @app.exception_handler(UnsupportedInputError)
    async def _unsupported_input_handler(_: Request, exc: UnsupportedInputError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": str(exc), "type": "unsupported_input"}},
        )

    @app.exception_handler(UpstreamError)
    async def _upstream_handler(_: Request, exc: UpstreamError) -> JSONResponse:
        return JSONResponse(
            status_code=502,
            content={"error": {"message": str(exc), "type": "upstream_error"}},
        )
