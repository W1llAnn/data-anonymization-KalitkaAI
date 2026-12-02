"""Ревизия отказов: каждый неподдерживаемый вход — понятная ошибка до модели
(финальный спринт, Р4 К2; дополнение к test_blocklist / test_files)."""

from __future__ import annotations

import base64

import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.unit


@pytest.fixture
async def limit_client(monkeypatch: pytest.MonkeyPatch, tmp_path) -> AsyncClient:
    """Сервис с лимитом файлов 1 МБ — для проверки отказа без гигантских payload."""
    from anongw.app import create_app

    monkeypatch.setenv("ANONGW_MAPPING_DB_PATH", str(tmp_path / "mapping.db"))
    monkeypatch.setenv("ANONGW_MODEL_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("ANONGW_SERVICE_API_KEY", "test-service-key")
    monkeypatch.setenv("ANONGW_MAX_FILE_MB", "1")
    from httpx import ASGITransport, AsyncClient

    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"Authorization": "Bearer test-service-key"},
    ) as http:
        yield http


def _file_part(filename: str, payload: bytes, mime: str = "application/octet-stream") -> dict:
    encoded = base64.b64encode(payload).decode("ascii")
    return {
        "type": "input_file",
        "filename": filename,
        "file_data": f"data:{mime};base64,{encoded}",
    }


def _message(content: list[dict]) -> dict:
    return {"model": "m", "input": [{"role": "user", "content": content}]}


async def test_oversized_file_rejected_with_limit_mentioned(limit_client: AsyncClient) -> None:
    # 1.1 МБ > лимита 1 МБ
    response = await limit_client.post(
        "/v1/responses",
        json=_message([_file_part("big.txt", b"x" * (1024 * 1024 + 100 * 1024), "text/plain")]),
    )
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["type"] == "unsupported_input"
    assert "1 МБ" in body["error"]["message"]


async def test_legacy_doc_rejected(client: AsyncClient) -> None:
    response = await client.post(
        "/v1/responses", json=_message([_file_part("old.doc", b"\xd0\xcf\x11\xe0")])
    )
    assert response.status_code == 400
    assert "TXT и DOCX" in response.json()["error"]["message"]


async def test_rtf_rejected(client: AsyncClient) -> None:
    rtf = b"{\\rtf1\\ansi Hello}"
    response = await client.post("/v1/responses", json=_message([_file_part("doc.rtf", rtf)]))
    assert response.status_code == 400
    assert "TXT и DOCX" in response.json()["error"]["message"]


async def test_unknown_role_rejected(client: AsyncClient) -> None:
    body = {"model": "m", "input": [{"role": "bot", "content": "текст"}]}
    response = await client.post("/v1/responses", json=body)
    assert response.status_code == 400
    assert "role" in response.json()["error"]["message"]


async def test_filename_without_extension_rejected(client: AsyncClient) -> None:
    response = await client.post(
        "/v1/responses", json=_message([_file_part("noext", "текст".encode(), "text/plain")])
    )
    assert response.status_code == 400
    assert "без расширения" in response.json()["error"]["message"]


async def test_empty_tools_list_accepted(client: AsyncClient) -> None:
    """Пустой tools не запрещён профилем — принимается схемой."""
    body = {"model": "m", "input": "текст", "tools": []}
    response = await client.post("/v1/responses", json=body)
    # 502: схема и конвейер пройдены, модель недоступна в unit-фикстуре
    assert response.status_code == 502
