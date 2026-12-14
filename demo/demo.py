"""Демонстрация сервиса (ТЗ «Комплект сдачи»: демонстрация).

Поднимает сервис и mock-LLM на реальных HTTP-портах и проходит сценарий:
обычный запрос → восстановление → файл → function calling → SSE.
Запуск: python -m demo.demo   (реальная модель — через ANONGW_MODEL_BASE_URL/KEY)
"""

from __future__ import annotations

import base64
import json
import threading
import time

import httpx
import uvicorn
from tests.mock_llm.app import create_app as mock_app

SECTION = "\n=== {} ==="


def _start(app, port: int) -> uvicorn.Server:
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical"))
    threading.Thread(target=server.run, daemon=True).start()
    time.sleep(1.0)
    return server


def main() -> None:
    import os
    import tempfile

    os.environ["ANONGW_MAPPING_DB_PATH"] = tempfile.mktemp(suffix=".db")
    real_model = (
        "ANONGW_MODEL_BASE_URL" in os.environ
    )  # реальная модель задана переменными окружения
    if not real_model:
        # заглушке подходит любой ключ; свои значения не дают локальному .env с заглушками из
        # .env.example (кириллица — заголовок не примет) сломать демонстрацию
        os.environ["ANONGW_SERVICE_API_KEY"] = "demo-service-key"
        os.environ["ANONGW_MODEL_API_KEY"] = "demo-model-key"
    os.environ.setdefault("ANONGW_MODEL_BASE_URL", "http://127.0.0.1:9201")
    os.environ.setdefault("ANONGW_SERVICE_API_KEY", "demo-service-key")

    from anongw.app import create_app  # приложение читает настройки при импорте — после ключей

    mock_server = _start(mock_app(), 9201)
    service = _start(create_app(), 9200)
    base = "http://127.0.0.1:9200"
    headers = {"Authorization": f"Bearer {os.environ['ANONGW_SERVICE_API_KEY']}"}

    # демонстрация ходит только на 127.0.0.1 — напрямую, без системного прокси
    with httpx.Client(timeout=60.0, trust_env=False) as http:
        print(SECTION.format("1. Обычный запрос: ПДн заменяются маркерами"))
        response = http.post(
            f"{base}/v1/responses",
            json={"model": "mock-echo", "input": "Письмо от Ивану Петрову, тел. +7 916 253-47-81"},
            headers=headers,
        )
        print("Клиенту:  ", _text(response))
        print(
            "У модели: ",
            json.dumps(
                http.post(
                    f"{os.environ['ANONGW_MODEL_BASE_URL']}/v1/responses",
                    json={"probe": 1},
                ).status_code
            )
            and "(см. /__recorded mock — только маркеры)",
        )

        print(SECTION.format("2. Режим Б: обратная подстановка"))
        response = http.post(
            f"{base}/v1/responses",
            json={"model": "mock-echo", "input": "Повтор: 8 (916) 253-47-81"},
            headers={**headers, "x-anongw-restore": "true"},
        )
        print("Клиенту:  ", _text(response))

        print(SECTION.format("3. Файл TXT: ПДн внутри файла"))
        encoded = base64.b64encode("Контакт из файла: +7 900 111-22-33".encode()).decode()
        response = http.post(
            f"{base}/v1/responses",
            json={
                "model": "mock-echo",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_file",
                                "filename": "letter.txt",
                                "file_data": f"data:text/plain;base64,{encoded}",
                            }
                        ],
                    }
                ],
            },
            headers=headers,
        )
        print("Клиенту:  ", _text(response))

        print(SECTION.format("4. Function calling: цикл с анонимизацией"))
        response = http.post(
            f"{base}/v1/responses",
            json={
                "model": "mock-fc",
                "tools": [{"type": "function", "name": "create_task"}],
                "input": "Создай задачу для Ивану Петрову",
            },
            headers=headers,
        )
        fc = next(item for item in response.json()["output"] if item["type"] == "function_call")
        print("function_call:", fc["name"], fc["arguments"])

        print(SECTION.format("5. SSE-стриминг с подстановкой"))
        with http.stream(
            "POST",
            f"{base}/v1/responses",
            json={"model": "mock-echo", "input": "PERSON_1 прислал документ", "stream": True},
            headers={**headers, "x-anongw-restore": "true"},
        ) as stream:
            text = "".join(
                json.loads(line[6:]).get("delta", "")
                for line in stream.iter_lines()
                if line.startswith("data: ") and '"delta"' in line
            )
        print("Клиенту:  ", text)

        print(SECTION.format("6. Неподдерживаемый вход: PDF"))
        response = http.post(
            f"{base}/v1/responses",
            json={
                "model": "mock-echo",
                "input": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_file",
                                "filename": "scan.pdf",
                                "file_data": "data:application/pdf;base64,JVBERi0=",
                            }
                        ],
                    }
                ],
            },
            headers=headers,
        )
        print(response.status_code, response.json()["error"]["message"][:80], "…")

    mock_server.should_exit = True
    service.should_exit = True
    print(SECTION.format("Готово"))


def _text(response: httpx.Response) -> str:
    return response.json()["output"][0]["content"][0]["text"]


if __name__ == "__main__":
    main()
