"""Не блокирует ли свёртка длинного текста остальные запросы (T-027).

Методика:
  - заглушка модели и сервис с моделью поднимаются на реальных HTTP-портах;
  - один поток шлёт запрос с текстом у предела ANONGW_NER_MAX_TOKENS (свёртка
    длится секунды), второй в это время опрашивает /health;
  - проверка пройдена, если каждый ответ /health пришёл быстрее --limit-ms.
    До выноса свёртки из цикла событий /health ждал столько же, сколько
    считается текст.

Запуск: python -m eval.health_probe [--model models/pii-v2] [--scope full]
Коды выхода: 0 — сервис отвечает во время свёртки, 1 — ждёт её окончания.
"""

from __future__ import annotations

import argparse
import os
import re
import socket
import statistics
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import uvicorn
from tests.mock_llm.app import create_app as mock_app

from anongw.app import create_app

API_KEY = "probe-key"
POLL_LIMIT = 12
_MARKER = re.compile(r"(?:PERSON|PHONE|EMAIL|ADDRESS|DOC_ID)_\d+")

# Имена вне словаря правил: их находит только модель
_NAMES = (
    "Виталий Багров",
    "Тамара Овчинникова-Шульц",
    "Руслан Гулямов",
    "Алевтина Ежель-Корнеева",
    "Прохор Царьков",
    "Злата Юркова-Данзан",
    "Матвей Заика",
    "Октябрина Лизунова-Фрай",
    "Елисей Шамрин",
    "Суламифь Тарасюк",
    "Гордей Хлюстов",
    "Аграфена Чмирь",
    "Лукьян Щепетнёв",
    "Евдокия Юрлова-Коваль",
    "Тимофей Эрдниев",
    "Глафира Яшагина",
)
_STREETS = (
    "Лизы Чайкиной",
    "Академика Королёва",
    "Ольминского",
    "Красных Зорь",
    "Генерала Ермолова",
    "Станиславского",
    "проезд Мирян",
    "Маршала Неделина",
)


def build_text(count: int) -> tuple[str, list[str]]:
    """`count` деловых предложений с подписью; вторым — значения для проверки утечек."""
    parts: list[str] = []
    secrets: list[str] = []
    for i in range(count):
        name = _NAMES[i % len(_NAMES)]
        phone = f"+7 93{i % 10} {100 + i % 800:03d}-{10 + i % 90:02d}-{i % 100:02d}"
        email = f"client{i}@example.org"
        passport = f"{45 + i % 10} {i % 100:02d} № {100000 + i * 7 % 900000:06d}"
        secrets += [name, phone, email, passport]
        parts.append(
            f"Менеджер {name} принял заказ по телефону {phone} и почте {email}, "
            f"паспорт {passport}. Доставка: г. Воронеж, ул. {_STREETS[i % len(_STREETS)]}, "
            f"д. {i % 50 + 1}, кв. {i % 120 + 1}. "
        )
    return "".join(parts), secrets


def fit_count(tokenize: Callable[[str], int], max_tokens: int) -> tuple[int, int]:
    """Сколько предложений влезает в предел по токенам; вторым — число токенов.
    Предложения разной длины (55–60 токенов), поэтому оценка по первому — только
    стартовая: счёт уточняется, пока текст не влезет в предел."""
    per_sentence = tokenize(build_text(1)[0])
    count = max(1, max_tokens // per_sentence)
    while count > 1 and tokenize(build_text(count)[0]) > max_tokens:
        count -= 1
    while tokenize(build_text(count + 1)[0]) <= max_tokens:
        count += 1
    return count, tokenize(build_text(count)[0])


def _start(app: object) -> tuple[uvicorn.Server, threading.Thread, int]:
    """Поднимает приложение на свободном порту (его выбирает система) и ждёт готовности."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="critical"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    # started выставляется после lifespan — сервис с моделью грузит веса несколько секунд;
    # не смог подняться — выставляет should_exit и ждёт уже нечего
    deadline = time.monotonic() + 240.0
    while not server.started and not server.should_exit and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("сервер не поднялся")
    return server, thread, port


def _stop(server: uvicorn.Server, thread: threading.Thread) -> None:
    """Останавливает сервис и ждёт выключения: пока он жив, база соответствий занята."""
    server.should_exit = True
    thread.join(timeout=60.0)


def _output_text(response: httpx.Response) -> str:
    return "".join(
        part.get("text", "")
        for item in response.json().get("output", [])
        for part in item.get("content", [])
    )


def _health_ms(client: httpx.Client, base: str) -> float:
    started = time.perf_counter()
    client.get(f"{base}/health").raise_for_status()
    return (time.perf_counter() - started) * 1000


def _probe(base: str, headers: dict[str, str], text: str, secrets: list[str]) -> dict[str, object]:
    result: dict[str, object] = {}
    with httpx.Client(timeout=600.0) as client:
        # прогрев: веса загружены, первая свёртка сделана
        client.post(
            f"{base}/v1/responses",
            json={"model": "mock-echo", "input": "Позвонить Виталию Багрову."},
            headers=headers,
        ).raise_for_status()
        result["baseline_ms"] = max(_health_ms(client, base) for _ in range(5))

        def long_request() -> None:
            started = time.perf_counter()
            try:
                response = client.post(
                    f"{base}/v1/responses",
                    json={"model": "mock-echo", "input": text},
                    headers=headers,
                )
                response.raise_for_status()
            except Exception as error:  # поток не может бросить в вызывающий — сохраняем
                result["error"] = error
                return
            result["seconds"] = time.perf_counter() - started
            result["output"] = _output_text(response)

        thread = threading.Thread(target=long_request)
        thread.start()
        time.sleep(0.3)
        during: list[float] = []
        while thread.is_alive() and len(during) < POLL_LIMIT:
            during.append(_health_ms(client, base))
            time.sleep(0.1)
        thread.join()

    if "error" in result:
        raise result["error"]  # type: ignore[misc]
    output = str(result["output"])
    result["during_ms"] = during
    result["markers"] = len(_MARKER.findall(output))
    result["leaks"] = sum(secret in output for secret in secrets)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Не блокирует ли свёртка длинного текста сервис")
    parser.add_argument("--model", type=Path, default=Path("models/pii-v2"))
    parser.add_argument("--scope", choices=("persons", "full"), default="full")
    parser.add_argument("--max-tokens", type=int, default=7900, help="размер текста замера")
    parser.add_argument(
        "--limit-ms", type=float, default=500.0, help="предел ответа /health во время свёртки"
    )
    args = parser.parse_args()

    # импорт внутри: сборке текста замера transformers не нужен
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(text: str) -> int:
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    count, tokens = fit_count(tokenize, args.max_tokens)
    text, secrets = build_text(count)

    # настройки сервиса читаются из окружения при создании приложения;
    # уборка временного каталога не должна заслонять итог проверки
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        mock_server, mock_thread, mock_port = _start(mock_app())
        os.environ.update(
            ANONGW_MAPPING_DB_PATH=os.path.join(folder, "mapping.db"),
            ANONGW_MODEL_BASE_URL=f"http://127.0.0.1:{mock_port}",
            ANONGW_SERVICE_API_KEY=API_KEY,
            ANONGW_NER_MODEL_PATH=str(args.model),
            ANONGW_NER_SCOPE=args.scope,
        )
        service_server, service_thread, service_port = _start(create_app())
        try:
            result = _probe(
                f"http://127.0.0.1:{service_port}",
                {"Authorization": f"Bearer {API_KEY}"},
                text,
                secrets,
            )
        finally:
            _stop(mock_server, mock_thread)
            _stop(service_server, service_thread)

    during = result["during_ms"]
    print(
        f"текст: {len(text)} символов, {tokens} токенов ({count} предложений); схема {args.scope}"
    )
    print(f"запрос: {result['seconds']:.2f} с; маркеров в ответе: {result['markers']}")
    print(f"утечек в ответе: {result['leaks']} из {len(secrets)} проверенных значений")
    print(f"/health без нагрузки: не дольше {result['baseline_ms']:.0f} мс")
    worst = max(during) if during else float("inf")
    if during:
        print(
            f"/health во время запроса ({len(during)} вызовов): {min(during):.0f} / "
            f"{statistics.median(during):.0f} / {worst:.0f} мс (мин / медиана / макс)"
        )
    if worst > args.limit_ms:
        reason = (
            "запрос закончился раньше первого опроса /health"
            if not during
            else f"/health во время свёртки ждал {worst:.0f} мс"
        )
        print(f"НЕ ПРОЙДЕНО: {reason} (предел {args.limit_ms:.0f} мс)")
        raise SystemExit(1)
    print(f"ПРОЙДЕНО: сервис отвечает во время свёртки (предел {args.limit_ms:.0f} мс)")


if __name__ == "__main__":
    main()
