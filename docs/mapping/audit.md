# Аудит изоляции и TTL соответствий

> Р5, финальный спринт (push 08). Сводка гарантий с ссылками на тесты —
> артефакт для отчёта и защиты. Схема хранения: `src/anongw/mapping/schema.sql`.

## Гарантии изоляции

| Гарантия | Механизм | Тест |
|---|---|---|
| Ключ соответствия всегда `(user_id, context_id, marker)` | UNIQUE в DDL + составной ключ во всех запросах | `test_mapping_sqlite.py::test_isolation_by_user_and_context` |
| Одинаковый текст двух пользователей → независимые контексты | resolve_context ищет только внутри user_id | `test_e2e_m1.py::test_users_isolated_by_header` |
| **Одинаковый маркер разных пользователей → разные исходные значения при восстановлении** | Restorer читает по паре (user_id, context_id) | `test_isolation_e2e.py::test_036_same_marker_different_users_different_values` |
| Нумерация маркеров каждого пользователя независима и продолжается в его диалоге | `next_marker_number` в рамках (user_id, context_id) | `test_isolation_e2e.py::test_036_numbering_independent_across_conversations` |
| Изоляция сохраняется в SSE-потоке с подстановкой | StreamingRestorer создан с контекстом запроса | `test_isolation_e2e.py::test_036_users_isolated_in_stream_mode_b` |
| Пользователь идентифицируется заголовком `X-Anongw-User` | routes.py; без заголовка — `default` (один общий контекст для всех «анонимных» — **задокументированное ограничение MVP**: реальное выделение user_id — ответственность интегрирующей стороны) | — |

## Гарантии TTL

| Гарантия | Механизм | Тест |
|---|---|---|
| Просроченная запись невидима в любом чтении | `expires_at > now` в get / get_by_values / list_context / find_contexts_by_* | `test_mapping_sqlite.py::test_expired_record_is_invisible_and_cleanup_deletes` |
| Просроченный маркер не восстанавливается через API | e2e: ручное устаревание записей → restore отдаёт маркер как есть | `test_isolation_e2e.py::test_037_expired_ttl_marker_unknown_e2e` |
| Фоновая чистка удаляет ровно просроченные, живые не трогает | DELETE ... WHERE expires_at <= now | `test_ttl_review.py::test_stress_mixed_expired_and_alive` (500 записей / 100 контекстов) |
| Цикл чистки переживает сбой базы | try/except в задаче: лог + продолжение | `test_ttl_review.py::test_ttl_loop_survives_store_errors` |
| Корректность не зависит от фоновой чистки | фильтрация по expires_at в каждом запросе | по построению; e2e выше |
| TTL и интервал — строго положительные | `Settings`: `gt=0` | `test_ttl_review.py::test_settings_reject_non_positive_ttl` |

## Параметры эксплуатации

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `ANONGW_MAPPING_TTL_HOURS` | 24 | срок жизни соответствий (целые часы, > 0) |
| `ANONGW_CLEANUP_INTERVAL_SECONDS` | 60 | период фоновой чистки |

## Известные ограничения (документируем по ТЗ)

1. Сроки хранения задаются целыми часами; для секундных TTL в тестах
   используется прямой доступ к хранилищу (время ожидания в e2e не моделируется).
2. Клиент без заголовка `X-Anongw-User` попадает в общий контекст `default` —
   в проде интегрирующая сторона обязана передавать уникальный user_id.
3. Замена идентификаторов не гарантирует анонимность: личность может раскрыть
   контекст (ТЗ) — см. финальный README.
