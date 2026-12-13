"""Клиентский SDK OpenAI против сервиса с заглушкой (ТЗ п.7: интерфейс Responses API).

Проверяется настоящим клиентским кодом, а не нашим разбором SSE: SDK строит
объекты из того, что вернул сервис, и падает на любом отступлении от схемы.
pytest.importorskip: без пакета openai (pip install -e ".[dev]") — пропуск.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from anongw.app import create_app
from tests.conftest import TEST_SERVICE_KEY

pytestmark = pytest.mark.integration

_TOOLS = [{"type": "function", "name": "create_task", "parameters": {"type": "object"}}]


@pytest.fixture
async def sdk(monkeypatch: pytest.MonkeyPatch, tmp_path, mock_llm_url: str) -> AsyncIterator:
    openai = pytest.importorskip("openai")
    monkeypatch.setenv("ANONGW_MAPPING_DB_PATH", str(tmp_path / "mapping.db"))
    monkeypatch.setenv("ANONGW_MODEL_BASE_URL", mock_llm_url)
    monkeypatch.setenv("ANONGW_SERVICE_API_KEY", TEST_SERVICE_KEY)
    http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
    )
    yield openai.AsyncOpenAI(
        base_url="http://test/v1", api_key=TEST_SERVICE_KEY, http_client=http, max_retries=0
    )
    await http.aclose()


async def test_sdk_create_returns_typed_response(sdk) -> None:
    response = await sdk.responses.create(model="mock-echo", input="Тел. +7 916 253-47-81")

    assert response.output_text == "Тел. PHONE_1"
    assert response.status == "completed"
    assert response.object == "response"
    assert response.output[0].type == "message"


async def _stream_text(sdk, **kwargs) -> tuple[str, object]:
    """Текст из delta и итоговый объект — как их видит клиентский SDK."""
    async with sdk.responses.stream(**kwargs) as stream:
        deltas = [
            event.delta async for event in stream if event.type == "response.output_text.delta"
        ]
        final = await stream.get_final_response()
    return "".join(deltas), final


async def test_sdk_stream_deltas_match_final_response(sdk) -> None:
    """Помощник SDK responses.stream(): дельты и итоговый объект согласованы (ТЗ п.7)."""
    text = "Персона PERSON_1 пишет письмо"
    deltas, final = await _stream_text(sdk, model="mock-echo-3", input=text)

    assert deltas == final.output_text == text
    assert final.status == "completed"


async def test_sdk_stream_restore_mode_b(sdk) -> None:
    await sdk.responses.create(model="mock-echo", input="Тел. +7 916 253-47-81")

    deltas, final = await _stream_text(
        sdk,
        model="mock-echo-3",
        input="Тел. PHONE_1",
        extra_headers={"x-anongw-restore": "true"},
    )

    assert deltas == final.output_text == "Тел. +7 916 253-47-81"


async def test_sdk_function_call_round_trip(sdk) -> None:
    """Цикл function calling объектами SDK: вызов функции → результат → финальный ответ."""
    first = await sdk.responses.create(model="mock-fc", tools=_TOOLS, input="Создай задачу")
    call = first.output[0]
    assert call.type == "function_call"
    assert call.call_id == "call_1"

    second = await sdk.responses.create(
        model="mock-fc",
        tools=_TOOLS,
        input=[
            call,
            {"type": "function_call_output", "call_id": call.call_id, "output": "готово"},
        ],
    )

    assert second.output_text == "CYCLE_DONE"


async def test_sdk_second_turn_with_echoed_output(sdk, mock_llm_url: str) -> None:
    """Второй ход диалога: клиент возвращает прошлый ответ объекта SDK как есть
    (message с type/id/status, output_text с аннотацией) плюс обычные параметры генерации."""
    import json

    import httpx

    first = await sdk.responses.create(model="mock-echo", input="Письмо от Ивана Петрова")
    async with httpx.AsyncClient() as http:
        await http.delete(f"{mock_llm_url}/__recorded")

    second = await sdk.responses.create(
        model="mock-echo",
        input=[first.output[0], {"role": "user", "content": "Тел. +7 916 253-47-81"}],
        temperature=0.3,
        max_output_tokens=256,
    )

    # Заглушка echoing-модели отвечает текстом первого элемента input — им стало
    # возвращённое прошлое сообщение; оно прошло насквозь с маркером
    assert second.output_text == "Письмо от PERSON_1"
    async with httpx.AsyncClient() as http:
        sent = (await http.get(f"{mock_llm_url}/__recorded")).json()[0]["payload"]
    echoed, followup = sent["input"]
    assert echoed["type"] == "message" and echoed["id"] == first.output[0].id
    assert echoed["content"][0]["type"] == "output_text"
    assert followup == {"role": "user", "content": "Тел. PHONE_1"}
    assert "Иван" not in json.dumps(sent, ensure_ascii=False)
    assert "+7 916 253-47-81" not in json.dumps(sent, ensure_ascii=False)
    assert sent["temperature"] == 0.3 and sent["max_output_tokens"] == 256


async def test_sdk_rejects_state_fields_before_model(sdk) -> None:
    """previous_response_id по-прежнему вне профиля: SDK получает 400, модель не зовётся."""
    openai = pytest.importorskip("openai")

    with pytest.raises(openai.BadRequestError) as info:
        await sdk.responses.create(
            model="mock-echo", input="текст", extra_body={"previous_response_id": "resp_1"}
        )

    assert "previous_response_id" in str(info.value)
    assert "вне проверенного профиля" in str(info.value)
