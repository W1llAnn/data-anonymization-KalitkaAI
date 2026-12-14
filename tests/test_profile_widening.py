"""Профиль запроса: параметры генерации и история второго хода (ТЗ п.6–7).

Что прозрачно для защиты — принимается и передаётся модели: temperature и
другие параметры, strict у функции, прошлое сообщение (type/status/id,
output_text, refusal), рассуждения. Что выводит диалог из-под контроля
сервиса — по-прежнему отклоняется до модели с понятным сообщением.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient

from anongw.app import create_app
from anongw.upstream.client import HttpxUpstreamClient

pytestmark = pytest.mark.unit

_KEY = "test-service-key"

_OK_RESPONSE: dict = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "mock-echo",
    "output": [{"id": "msg_1", "type": "message", "role": "assistant", "content": []}],
}


@pytest.fixture
async def captured(monkeypatch: pytest.MonkeyPatch, tmp_path) -> dict:
    """Внешняя модель, запоминающая payload (возвращаемый ответ тесту не важен)."""
    seen: dict = {}

    async def create_response(self, payload: dict) -> dict:
        seen["payload"] = payload
        return _OK_RESPONSE

    async def stream_response(self, payload: dict):
        seen["payload"] = payload
        for _ in []:
            yield ""

    monkeypatch.setenv("ANONGW_MAPPING_DB_PATH", str(tmp_path / "mapping.db"))
    monkeypatch.setenv("ANONGW_SERVICE_API_KEY", _KEY)
    monkeypatch.setattr(HttpxUpstreamClient, "create_response", create_response)
    monkeypatch.setattr(HttpxUpstreamClient, "stream_response", stream_response)
    return seen


@pytest.fixture
async def profile_client(captured: dict) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(
        transport=ASGITransport(app=create_app()),
        base_url="http://test",
        headers={"Authorization": f"Bearer {_KEY}"},
    ) as http:
        yield http


def _generation(**overrides) -> dict:
    params: dict = {
        "temperature": 0.2,
        "top_p": 0.9,
        "max_output_tokens": 512,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "presence_penalty": 0.1,
        "frequency_penalty": 0.2,
        "reasoning": {"effort": "low", "summary": "auto"},
        "text": {"format": {"type": "json_schema", "name": "x", "schema": {}}, "verbosity": "low"},
    }
    params.update(overrides)
    return params


async def test_generation_params_forwarded_to_model(
    profile_client: AsyncClient, captured: dict
) -> None:
    params = _generation()
    response = await profile_client.post(
        "/v1/responses", json={"model": "m", "input": "текст", **params}
    )

    assert response.status_code == 200
    for name, value in params.items():
        assert captured["payload"][name] == value, name


async def test_generation_params_omitted_when_client_did_not_set_them(
    profile_client: AsyncClient, captured: dict
) -> None:
    await profile_client.post("/v1/responses", json={"model": "m", "input": "текст"})

    for name in _generation():
        assert name not in captured["payload"], name


async def test_tool_choice_function_and_tool_strict_forwarded(
    profile_client: AsyncClient, captured: dict
) -> None:
    tools = [{"type": "function", "name": "create_task", "strict": True}]
    await profile_client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": "Создай задачу",
            "tools": tools,
            "tool_choice": {"type": "function", "name": "create_task"},
        },
    )

    assert captured["payload"]["tools"] == [
        {
            "type": "function",
            "name": "create_task",
            "description": None,
            "parameters": None,
            "strict": True,
        }
    ]
    assert captured["payload"]["tool_choice"] == {"type": "function", "name": "create_task"}


async def test_stream_request_forwards_params_too(
    profile_client: AsyncClient, captured: dict
) -> None:
    response = await profile_client.post(
        "/v1/responses",
        json={"model": "m", "input": "текст", "stream": True, "temperature": 0.5},
    )

    assert response.status_code == 200
    assert captured["payload"]["stream"] is True
    assert captured["payload"]["temperature"] == 0.5


async def test_invalid_generation_params_rejected(profile_client: AsyncClient) -> None:
    response = await profile_client.post(
        "/v1/responses", json={"model": "m", "input": "текст", "max_output_tokens": 0}
    )

    assert response.status_code == 400
    assert "max_output_tokens" in response.json()["error"]["message"]


async def test_second_turn_history_forwarded_with_pii_anonymized(
    profile_client: AsyncClient, captured: dict
) -> None:
    """Клиент возвращает прошлый ответ модели (второй ход диалога): сообщение с
    type/id/status, output_text с аннотацией, отказ, рассуждение, результат функции."""
    history = [
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": "Нужно позвонить Ивану Петрову"}],
            "encrypted_content": "opaque",
            "status": "completed",
        },
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "text": "Свяжусь с Иваном Петровым",
                    "annotations": [{"type": "url_citation", "url": "https://e.com", "title": "т"}],
                }
            ],
        },
        {
            "type": "message",
            "id": "msg_2",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "refusal", "refusal": "Номер +7 916 253-47-81 не сообщаю"}],
        },
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "create_task",
            "arguments": '{"title": "Звонок Ивану Петрову"}',
            "status": "completed",
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "Задача для Ивана Петрова создана",
        },
    ]

    response = await profile_client.post("/v1/responses", json={"model": "m", "input": history})

    assert response.status_code == 200
    sent = captured["payload"]["input"]
    assert [item["type"] for item in sent] == [
        "reasoning",
        "message",
        "message",
        "function_call",
        "function_call_output",
    ]
    reasoning, message, refusal, call, result = sent
    # Рассуждение: текст анонимизован, шифрованный блоб и id — как есть
    assert reasoning["id"] == "rs_1" and reasoning["encrypted_content"] == "opaque"
    assert reasoning["summary"] == [{"type": "summary_text", "text": "Нужно позвонить PERSON_1"}]
    # Прошлое сообщение сохраняет форму output_text (модель ждёт именно его)
    assert message["id"] == "msg_1" and message["status"] == "completed"
    assert message["content"] == [
        {
            "type": "output_text",
            "text": "Свяжусь с PERSON_1",
            "annotations": [{"type": "url_citation", "url": "https://e.com", "title": "т"}],
        }
    ]
    assert refusal["content"] == [{"type": "refusal", "refusal": "Номер PHONE_1 не сообщаю"}]
    assert call["arguments"] == '{"title": "Звонок PERSON_1"}'
    assert result["output"] == "Задача для PERSON_1 создана"
    assert "Иван" not in str(sent) and "+7 916 253-47-81" not in str(sent)


async def test_plain_message_without_type_still_accepted(
    profile_client: AsyncClient, captured: dict
) -> None:
    await profile_client.post(
        "/v1/responses",
        json={"model": "m", "input": [{"role": "user", "content": "Привет"}]},
    )

    assert captured["payload"]["input"] == [{"role": "user", "content": "Привет"}]


async def test_state_and_identity_fields_still_rejected(profile_client: AsyncClient) -> None:
    for field, value in [
        ("user", "user-123"),
        ("metadata", {"a": 1}),
        ("previous_response_id", "resp_1"),
        ("conversation", "conv_1"),
        ("background", True),
    ]:
        body: dict = {"model": "m", "input": "текст"}
        body[field] = value
        response = await profile_client.post("/v1/responses", json=body)

        assert response.status_code == 400, field
        assert field in response.json()["error"]["message"]
        assert "вне проверенного профиля" in response.json()["error"]["message"]


async def test_unknown_input_item_type_explained_in_one_phrase(profile_client: AsyncClient) -> None:
    response = await profile_client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": [{"type": "web_search_call", "id": "ws_1", "status": "completed"}],
        },
    )

    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert "web_search_call" in message
    assert "message, function_call, function_call_output, reasoning" in message
    assert "Input should be" not in message  # без технического перечисления объединения


async def test_malformed_known_item_reports_the_real_problem(profile_client: AsyncClient) -> None:
    response = await profile_client.post(
        "/v1/responses", json={"model": "m", "input": [{"type": "message", "role": "user"}]}
    )

    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert "content" in message and "Field required" in message
    assert "не поддерживается" not in message  # тип известный — дело не в нём
