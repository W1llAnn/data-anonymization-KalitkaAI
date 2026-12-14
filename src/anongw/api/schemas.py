"""Схемы проверенного профиля Responses API (неделя 2, пуш 1, Р1).

Запрос — что принимаем: model, instructions, input (строка; сообщение с
текстовыми частями и inline-файлами; элементы истории — вызовы функций,
их результаты, рассуждения), tools (function), параметры генерации
(temperature, max_output_tokens, tool_choice и другие), stream, store=false.

Профиль делится на две части. Параметры генерации и элементы истории
прозрачны для защиты: они либо не несут ПДн, либо их тексты анонимизируются,
и они передаются модели. Всё, что выводит диалог из-под контроля сервиса —
серверное состояние (previous_response_id, conversation, background,
store=true), идентификаторы и метаданные запроса (user, metadata), ссылки на
файлы вместо содержимого (file_id/file_url), изображения и непрозрачные
поля — отклоняется на этапе валидации, ДО обращения к модели.
Матрица: docs/compatibility_matrix.md.
"""

from __future__ import annotations

import time
import uuid
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# --- Части сообщений ---


class InputTextPart(BaseModel):
    """Текстовая часть сообщения."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["input_text"]
    text: str


class InputFilePart(BaseModel):
    """Inline-файл: только file_data (data URI) и имя для определения формата.

    filename обязателен: по нему определяется формат (docs/files/README.md).
    file_id и file_url в профиле отсутствуют — их передача даст понятную ошибку
    «неизвестное поле».
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["input_file"]
    filename: str
    file_data: str


class OutputTextPart(BaseModel):
    """Текст прошлого ответа модели: клиент возвращает его в истории второго хода."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["output_text"]
    text: str
    annotations: list[Any] = Field(default_factory=list)


class RefusalPart(BaseModel):
    """Отказ модели в прошлом ответе — тоже текст истории."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["refusal"]
    refusal: str


ContentPart = Annotated[
    InputTextPart | InputFilePart | OutputTextPart | RefusalPart, Field(discriminator="type")
]

# --- Элементы input ---


class MessageItem(BaseModel):
    """Сообщение: роль и текстовые части.

    С type/id/status — в том виде, в каком оно приходит в output ответа:
    так клиент возвращает прошлое сообщение модели во втором ходе диалога.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["message"] | None = None
    id: str | None = None
    role: Literal["user", "assistant", "system", "developer"]
    content: str | list[ContentPart]
    status: Literal["in_progress", "completed", "incomplete"] | None = None


class FunctionTool(BaseModel):
    """Определение функции — единственный поддерживаемый тип инструментов (ТЗ п.6)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["function"]
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class FunctionCallInputItem(BaseModel):
    """Вызов функции в истории (клиент возвращает его в следующем запросе).

    id/call_id/name сохраняются как есть; arguments — JSON-строка, ПДн внутри
    обрабатываются конвейером с сохранением структуры (ТЗ п.6).
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["function_call"]
    id: str
    call_id: str
    name: str
    arguments: str
    status: Literal["in_progress", "completed", "failed"] | None = None


class FunctionCallOutputItem(BaseModel):
    """Результат выполнения функции от клиента: текст анонимизируется конвейером."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["function_call_output"]
    call_id: str
    output: str


class ReasoningText(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    text: str


class ReasoningInputItem(BaseModel):
    """Рассуждение модели из прошлого ответа.

    Моделям с рассуждениями его нужно возвращать в истории между вызовами
    функций. Тексты резюме анонимизируются; encrypted_content — шифрованный
    блоб самой модели, проходит как есть.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["reasoning"]
    id: str | None = None
    summary: list[ReasoningText] | None = None
    content: list[ReasoningText] | None = None
    encrypted_content: str | None = None
    status: Literal["in_progress", "completed", "incomplete"] | None = None


InputItem = MessageItem | FunctionCallInputItem | FunctionCallOutputItem | ReasoningInputItem

# --- Параметры генерации: ПДн не несут, передаются модели ---


class FunctionChoice(BaseModel):
    """Выбор конкретной функции в tool_choice."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["function"]
    name: str


ToolChoice = Literal["auto", "none", "required"] | FunctionChoice


class ReasoningConfig(BaseModel):
    """Настройки рассуждений (effort, summary)."""

    model_config = ConfigDict(extra="forbid")

    effort: str | None = None
    summary: str | None = None


class TextConfig(BaseModel):
    """Формат ответа (format — в том числе json_schema, verbosity)."""

    model_config = ConfigDict(extra="forbid")

    format: dict[str, Any] | None = None
    verbosity: str | None = None


_GENERATION_FIELDS = (
    "temperature",
    "top_p",
    "max_output_tokens",
    "tool_choice",
    "parallel_tool_calls",
    "presence_penalty",
    "frequency_penalty",
    "reasoning",
    "text",
)


class ResponsesApiRequest(BaseModel):
    """Тело POST /v1/responses в пределах проверенного профиля."""

    model_config = ConfigDict(extra="forbid")

    model: str
    instructions: str | None = None
    input: str | list[InputItem]
    tools: list[FunctionTool] | None = None
    stream: bool = False
    store: Literal[False] = False  # store=true отклоняется валидацией

    temperature: float | None = None
    top_p: float | None = None
    max_output_tokens: int | None = Field(default=None, gt=0)
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    reasoning: ReasoningConfig | None = None
    text: TextConfig | None = None

    @field_validator("input")
    @classmethod
    def _reject_empty_input(cls, value: str | list[InputItem]) -> str | list[InputItem]:
        if isinstance(value, str) and not value.strip():
            raise ValueError("input не должен быть пустой строкой")
        if isinstance(value, list) and not value:
            raise ValueError("input не должен быть пустым списком")
        return value

    def generation_params(self) -> dict[str, Any]:
        """Параметры генерации для внешней модели: только заданные клиентом."""
        params: dict[str, Any] = {}
        for name in _GENERATION_FIELDS:
            value = getattr(self, name)
            if value is not None:
                params[name] = (
                    value.model_dump(exclude_none=True) if isinstance(value, BaseModel) else value
                )
        return params


# --- Объект ответа ---
# Маршрут передаёт клиенту объект внешней модели как есть (с подстановкой в
# режиме Б); классы ниже описывают форму этого объекта и служат тестам.


class OutputMessage(BaseModel):
    id: str
    type: Literal["message"]
    role: Literal["assistant"]
    status: Literal["in_progress", "completed", "failed"]
    content: list[OutputTextPart]


class FunctionCallItem(BaseModel):
    """Вызов функции в output: id/call_id сохраняются как есть (ТЗ п.6)."""

    id: str
    type: Literal["function_call"]
    call_id: str
    name: str
    arguments: str  # JSON-строка; ПДн внутри — только маркеры
    status: Literal["in_progress", "completed", "failed"] = "completed"


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


OutputItem = Annotated[OutputMessage | FunctionCallItem, Field(discriminator="type")]


class ResponseObject(BaseModel):
    """Ответ клиенту в совместимой форме."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: f"resp_{uuid.uuid4().hex[:24]}")
    object: Literal["response"] = "response"
    created_at: int = Field(default_factory=lambda: int(time.time()))
    status: Literal["in_progress", "completed", "failed"]
    model: str
    output: list[OutputItem] = Field(default_factory=list)
    usage: Usage | None = None
