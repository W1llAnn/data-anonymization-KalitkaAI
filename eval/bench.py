"""Замер добавленной задержки p50/p95 и памяти (ТЗ п.10, Р6).

Методика:
  - сервис и mock-LLM поднимаются на реальных HTTP-портах;
  - N=30 запросов на размер текста (1/10/100 КБ) — напрямую в mock и через
    сервис (анонимизация + подстановка в цепочке);
  - добавленная задержка = (через сервис) − (напрямую);
  - память: пик аллокаций Python (tracemalloc) и RSS процесса при запросах
    через сервис.

Запуск: python -m eval.bench [--out файл]  →  отчёт в stdout; с --out — ещё и в файл.
docs/ml/benchmarks.md скрипт не перезаписывает: таблица раздела 1 перенесена туда из
этого отчёта, а разделы 2–3 (детектор с моделью, Docker) сделаны другими замерами.
"""

from __future__ import annotations

import argparse
import platform
import socket
import threading
import time
import tracemalloc
from pathlib import Path

import httpx
import psutil
import uvicorn
from tests.mock_llm.app import create_app as mock_app

from anongw.app import create_app

N_REQUESTS = 30
SIZES = {"1 КБ": 1024, "10 КБ": 10 * 1024, "100 КБ": 100 * 1024}


def _start(app) -> tuple[uvicorn.Server, threading.Thread, int]:
    """Приложение на свободном порту (выбирает система): фиксированный может быть занят."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="critical"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30.0
    while not server.started and not server.should_exit and time.monotonic() < deadline:
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError("сервер не поднялся")
    return server, thread, port


def _stop(server: uvicorn.Server, thread: threading.Thread) -> None:
    """Останавливает приложение и ждёт выключения: пока сервис жив, база соответствий занята."""
    server.should_exit = True
    thread.join(timeout=60.0)


def _measure(
    url: str, client: httpx.Client, payload: dict, repeats: int, headers: dict | None = None
) -> list[float]:
    times: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        response = client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        times.append((time.perf_counter() - started) * 1000)
    return times


def _percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(share * (len(ordered) - 1))))
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser(description="Замер добавленной задержки и памяти сервиса")
    parser.add_argument("--out", type=Path, default=None, help="сохранить отчёт в файл")
    args = parser.parse_args()

    import os
    import shutil
    import tempfile

    folder = tempfile.mkdtemp(prefix="anongw-bench-")
    os.environ["ANONGW_MAPPING_DB_PATH"] = os.path.join(folder, "mapping.db")
    os.environ["ANONGW_SERVICE_API_KEY"] = "bench-key"

    mock_server, mock_thread, mock_port = _start(mock_app())
    os.environ["ANONGW_MODEL_BASE_URL"] = f"http://127.0.0.1:{mock_port}"
    service_server, service_thread, service_port = _start(create_app())
    service_url = f"http://127.0.0.1:{service_port}/v1/responses"
    mock_url = f"http://127.0.0.1:{mock_port}/v1/responses"

    headers = {"Authorization": "Bearer bench-key"}
    rows: list[dict[str, object]] = []

    with httpx.Client(timeout=60.0) as client:
        # прогрев
        client.post(
            service_url,
            json={"model": "mock-echo", "input": "текст"},
            headers=headers,
        )
        client.post(mock_url, json={"model": "mock-echo", "input": "текст"})

        process = psutil.Process()
        rss_before = process.memory_info().rss / (1024 * 1024)

        for label, size in SIZES.items():
            filler = "Запись о ходе работ номер 12345. " * (size // 32)
            payload = {"model": "mock-echo", "input": filler}

            direct = _measure(mock_url, client, payload, N_REQUESTS)

            tracemalloc.start()
            through = _measure(service_url, client, payload, N_REQUESTS, headers)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            rows.append(
                {
                    "size": label,
                    "direct_p50": round(_percentile(direct, 0.5), 1),
                    "direct_p95": round(_percentile(direct, 0.95), 1),
                    "through_p50": round(_percentile(through, 0.5), 1),
                    "through_p95": round(_percentile(through, 0.95), 1),
                    "added_p50": round(_percentile(through, 0.5) - _percentile(direct, 0.5), 1),
                    "added_p95": round(_percentile(through, 0.95) - _percentile(direct, 0.95), 1),
                    "python_peak_mb": round(peak / (1024 * 1024), 2),
                }
            )

        rss_after = process.memory_info().rss / (1024 * 1024)

    _stop(mock_server, mock_thread)
    _stop(service_server, service_thread)
    shutil.rmtree(folder, ignore_errors=True)

    equipment = (
        f"{platform.machine()}, {platform.processor() or platform.cpu_arch()}; "
        f"RAM {psutil.virtual_memory().total / (1024**3):.0f} ГБ; "
        f"Python {platform.python_version()}"
    )

    lines = [
        "# Замеры: добавленная задержка и память (ТЗ п.10)",
        "",
        f"Оборудование: {equipment}",
        f"Upstream: локальная заглушка (mock-LLM); запросов на точку: {N_REQUESTS}; ",
        f"RSS процесса сервиса: {rss_before:.0f} → {rss_after:.0f} МБ (после всех прогонов).",
        "",
        "| Текст | Напрямую p50/p95, мс | Через сервис p50/p95, мс | "
        "Добавленная p50/p95, мс | Память (пик Python), МБ |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['size']} | {row['direct_p50']}/{row['direct_p95']} "
            f"| {row['through_p50']}/{row['through_p95']} "
            f"| **{row['added_p50']}/{row['added_p95']}** "
            f"| {row['python_peak_mb']} |"
        )
    lines += [
        "",
        "Замечания по методике:",
        "",
        "- «Напрямую» — тот же запрос в mock-LLM без сервиса; добавленная задержка",
        "  включает анонимизацию (правила+словарь), resolve_context, HTTP-хоп и",
        "  сборку ответа.",
        "- Замеры против заглушки: задержка самой модели не учитывается —",
        "  измерена именно добавка сервиса, как того требует ТЗ.",
        "- RSS ≈ базовая память процесса uvicorn+Python; пик аллокаций Python —",
        "  верхняя оценка рабочих структур на запрос 100 КБ.",
    ]

    print("\n".join(lines))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
        print(f"\n→ {args.out}")


if __name__ == "__main__":
    main()
