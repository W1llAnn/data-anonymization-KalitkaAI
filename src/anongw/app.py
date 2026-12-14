"""Сборка приложения: компоненты соединяются по контрактам contracts.py."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI

from anongw import __version__
from anongw.anonymizer.persistent import PersistentAnonymizer
from anongw.api.errors import register_error_handlers
from anongw.api.routes import router
from anongw.config import Settings
from anongw.contracts import MappingStore
from anongw.files.extractor import TxtDocxFileExtractor
from anongw.logging_sanitizer import install_root_scrubber
from anongw.mapping.sqlite_store import SqliteMappingStore
from anongw.restorer.service import MappingRestorer
from anongw.upstream.client import HttpxUpstreamClient

_logger = logging.getLogger("anongw.mapping")


async def _ttl_cleanup_loop(store: MappingStore, interval_seconds: int) -> None:
    """Фоновая очистка просроченных записей (план: docs/mapping/context-id.md).

    Ошибка одной итерации (например, временная недоступность базы) не убивает
    задачу: логируем и продолжаем — фильтрация по expires_at идёт в каждом
    запросе, так что корректность от фоновой чистки не зависит.
    """
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            removed = await store.cleanup_expired()
        except Exception:  # noqa: BLE001 — задача обязана пережить любой сбой итерации
            _logger.exception("TTL-очистка: ошибка итерации, продолжаю работу")
            continue
        if removed:
            _logger.info("TTL-очистка: удалено записей — %d", removed)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    model = app.state.ner_model
    if model is not None:
        # Веса грузятся до приёма запросов и вне потока обработки запросов
        await asyncio.to_thread(model.load)
    task = asyncio.create_task(
        _ttl_cleanup_loop(app.state.mapping_store, app.state.settings.cleanup_interval_seconds)
    )
    yield
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    # Ресурсы закрываются при выключении: соединение с базой иначе занято до выхода
    # процесса, соединения с моделью — держатся открытыми. У каркасных реализаций
    # (без aclose / close) закрывать нечего
    close_upstream = getattr(app.state.upstream, "aclose", None)
    if close_upstream is not None:
        await close_upstream()
    close_store = getattr(app.state.mapping_store, "close", None)
    if close_store is not None:
        close_store()


def create_app() -> FastAPI:
    settings = Settings()

    app = FastAPI(title="anongw", version=__version__, lifespan=_lifespan)
    register_error_handlers(app)
    app.include_router(router)
    install_root_scrubber()  # ПДн не проходят в логи ни при каком сообщении

    mapping_store = SqliteMappingStore(settings.mapping_db_path, settings.mapping_ttl_hours)
    app.state.settings = settings
    app.state.mapping_store = mapping_store
    app.state.ner_model = None
    if settings.ner_model_path:
        # Гибрид: правила + локальная BIO-модель (ТЗ п.1, комбинированный метод)
        from anongw.anonymizer.hybrid import HybridAnonymizer
        from anongw.anonymizer.ner_model import NerModel

        model = NerModel(
            settings.ner_model_path,
            settings.ner_threshold,
            max_tokens=settings.ner_max_tokens,
        )
        # Чекпойнт и torch на месте — иначе сервис не стартует (а не 500 на первом запросе)
        model.check_available()
        app.state.ner_model = model
        app.state.anonymizer = HybridAnonymizer(mapping_store, model, scope=settings.ner_scope)
        _logger.info(
            "Гибридная анонимизация: модель %s, область %s",
            settings.ner_model_path,
            settings.ner_scope,
        )
    else:
        app.state.anonymizer = PersistentAnonymizer(mapping_store)
    app.state.restorer = MappingRestorer(mapping_store)
    app.state.extractor = TxtDocxFileExtractor(settings)
    app.state.upstream = HttpxUpstreamClient(settings)
    return app


app = create_app()
