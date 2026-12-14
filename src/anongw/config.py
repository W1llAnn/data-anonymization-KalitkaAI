"""Настройки сервиса из переменных окружения."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Все параметры читаются с префиксом ANONGW_ (см. .env.example)."""

    model_config = SettingsConfigDict(env_prefix="ANONGW_", env_file=".env", extra="ignore")

    # Раздельные ключи: клиент сервиса и доступ к внешней модели (ТЗ п.7)
    service_api_key: str = "dev-service-key"
    model_api_key: str = "dev-model-key"
    model_base_url: str = "http://localhost:9000"

    # Хранилище соответствий: срок жизни и интервал чистки — строго положительные
    mapping_db_path: str = "./mapping.db"
    mapping_ttl_hours: int = Field(default=24, gt=0)
    cleanup_interval_seconds: int = Field(default=60, gt=0)

    # Ограничение размера inline-файлов (МБ)
    max_file_mb: int = Field(default=10, gt=0)

    # Локальная BIO-модель (Р2): пусто — только правила; путь к чекпойнту — гибрид
    ner_model_path: str = ""
    ner_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    # Предел длины текста в режиме с моделью (токены): длиннее — 400, а не обрезка.
    # 8192 ≈ 35–40 КБ текста, 7–10 с на CPU; детекция идёт вне цикла событий —
    # сервис в это время отвечает другим запросам (persistent.find_spans)
    ner_max_tokens: int = Field(default=8192, gt=0)
    # Область модели: persons — PERSON/ADDRESS сверх правил (значение по умолчанию
    # в коде — прежняя схема); full — все пять типов первыми, правила — страховка,
    # словарь правит границы персон. Рекомендуется full: задана в compose и .env.example
    ner_scope: Literal["persons", "full"] = "persons"

    # Потоковая подстановка (Р5): предел буфера на разделённые маркеры
    restore_stream_buffer_max: int = Field(default=1024, gt=0)

    @field_validator("service_api_key", "model_api_key")
    @classmethod
    def _key_is_ascii(cls, value: str, info: ValidationInfo) -> str:
        """Оба ключа уходят в заголовок Authorization, а он не принимает не-ASCII: с кириллицей
        сервис стартовал и падал с 500 на первом запросе — теперь отказ при старте."""
        if not value.isascii():
            name = f"ANONGW_{(info.field_name or '').upper()}"
            raise ValueError(
                f"{name}: ключ должен состоять из ASCII-символов (латиница, цифры) — "
                "замените заглушку из .env.example"
            )
        return value
