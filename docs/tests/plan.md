# План и сверка интеграционных проверок (37)

> Реестр проверок и чем каждая закрыта по состоянию на 14.12.2026.
> Колонка «неделя» — когда проверка стала выполнимой по плану спринтов.

## Как устроены тесты

- Маркер `unit` — изолированные проверки компонентов (запуск: `pytest -m unit`).
- Маркер `integration` — сквозные проверки с mock-LLM на реальном HTTP
  (`pytest -m integration`). Фикстуры: `mock_llm_url` (сессия), `service_client`.
- Маркер `ml` — проверки с настоящим чекпойнтом (`models/pii-v2`) и torch;
  локально, в CI не запускаются (`pytest -m ml`).
- Маркер `real` — сценарий с настоящей внешней моделью; запускается только
  с её ключами (`pytest -m real`).
- Mock-LLM (`tests/mock_llm/app.py`) шлёт поток событий по спецификации
  Responses API и пишет payload и заголовок авторизации в `/__recorded` —
  на этом строятся проверки утечек и раздельных ключей.
- Часть сценариев идёт через настоящий клиентский SDK (OpenAI SDK):
  `tests/integration/test_sdk_protocol.py`.
- Условие всех утечек: известные исходные значения отсутствуют в перехваченном
  запросе к модели и в рабочих логах (ТЗ п.9).

## Реестр проверок

| № | Категория | Проверка | Неделя |
|---|-----------|----------|--------|
| 1 | Обычный ответ | `input` строка → текстовый ответ | 3 |
| 2 | Обычный ответ | `input` массив сообщений → ответ | 3 |
| 3 | Обычный ответ | `instructions` с ПДн анонимизируется | 3 |
| 4 | Обычный ответ | пустой `input` → понятная ошибка | 3 |
| 5 | Потоковый ответ | SSE-события в порядке спецификации | 4 |
| 6 | Потоковый ответ | delta согласованы с итоговым текстом | 7 |
| 7 | Потоковый ответ | `response.completed` содержит корректный объект | 4 |
| 8 | Потоковый ответ | отмена клиента завершает поток без зависания | 7 |
| 9 | Потоковый ответ | разрыв upstream → `response.failed` | 5 |
| 10 | Обратная подстановка | режим B в обычном ответе | 3 |
| 11 | Обратная подстановка | режим B в потоке | 6–7 |
| 12 | Обратная подстановка | маркер, разделённый между delta | 7 |
| 13 | Обратная подстановка | неизвестный маркер не восстанавливается | 3 |
| 14 | Обратная подстановка | маркеры, придуманные моделью, не восстанавливаются | 3 |
| 15 | Продолжение диалога | история в `input` продолжает нумерацию маркеров | 5 |
| 16 | Продолжение диалога | повторные упоминания — один маркер | 3 |
| 17 | Продолжение диалога | разные падежи имени → один маркер | 5 |
| 18 | Продолжение диалога | новый контекст → нумерация с начала | 5 |
| 19 | Function calling | вызов функции с ПДн в аргументах | 5 |
| 20 | Function calling | `function_call_output` с ПДн | 7 |
| 21 | Function calling | `id` и `call_id` сохраняются | 5 |
| 22 | Function calling | структура JSON-аргументов не искажается | 5 |
| 23 | Inline-файлы | TXT (UTF-8) проходит в конвейер | 3 |
| 24 | Inline-файлы | DOCX: параграфы и таблицы | 4 |
| 25 | Inline-файлы | TXT в CP1251/UTF-16 | 4 |
| 26 | Inline-файлы | PDF → понятная ошибка до модели | 3 |
| 27 | Inline-файлы | `file_id`/`file_url` → понятная ошибка | 3 |
| 28 | Inline-файлы | изображение → понятная ошибка | 3 |
| 29 | Inline-файлы | имя/метаданные файла не пересылаются модели | 4 |
| 30 | Ошибки | ошибка модели прокидывается клиенту | 5 |
| 31 | Ошибки | неподдерживаемое поле отклоняется | 3 |
| 32 | Ошибки | `store=true` отклоняется | 3 |
| 33 | Ошибки | некорректный JSON → понятная ошибка | 3 |
| 34 | Безопасность | ПДн отсутствуют в перехваченном запросе к модели | 3 |
| 35 | Безопасность | ПДн отсутствуют в логах сервиса | 8 |
| 36 | Безопасность | изоляция двух пользователей (одинаковый текст) | 5 |
| 37 | Безопасность | истёкший TTL → маркер неизвестен | 5 |

## Сверка реестра с тестами

Пути без каталога — `tests/integration/`; с каталогом — unit-тесты.

| № | Чем закрыто |
|---|---|
| 1 | `test_e2e_m1.py::test_e2e_string_input_anonymized` |
| 2 | `test_e2e_m1.py::test_instructions_and_array_input_anonymized` |
| 3 | там же (инструкции с ПДн анонимизируются) |
| 4 | `test_contract_profile.py::test_004_empty_input_rejected_with_clear_error` |
| 5 | `test_sse.py::test_005_stream_events_in_order`, `::test_stream_events_follow_responses_api_spec` |
| 6 | `test_sse.py::test_stream_completed_consistent_with_deltas`, `test_sdk_protocol.py::test_sdk_stream_deltas_match_final_response` |
| 7 | `test_contract_profile.py::test_007_response_object_contract` (не-поток), `test_sse.py::test_stream_completed_consistent_with_deltas` (объект в `response.completed`) |
| 8 | `test_final_gaps.py::test_008_client_cancel_completes_without_hang` |
| 9 | `test_sse_errors.py::test_009_upstream_failure_completes_stream_with_failed_event` |
| 10 | `test_e2e_restore.py::test_mode_b_restores_original_values`, `::test_mode_b_restores_across_requests` |
| 11 | `test_sse_restore.py::test_stream_restore_deltas_done_and_completed_agree`, `test_sdk_protocol.py::test_sdk_stream_restore_mode_b`, `test_isolation_e2e.py::test_036_users_isolated_in_stream_mode_b` |
| 12 | `test_sse_restore.py::test_stream_restore_deltas_done_and_completed_agree` (заглушка `mock-echo-3` режет маркер по 3 символа); буфер — `tests/test_sse_restore.py`, `tests/test_restore_stream.py` |
| 13 | `test_e2e_restore.py::test_mode_b_keeps_unknown_markers`, `test_sse_restore.py::test_stream_restore_unknown_marker_stays` |
| 14 | `tests/test_restore_static.py::test_unknown_marker_not_restored`, `test_e2e_restore.py::test_mode_b_keeps_unknown_markers` |
| 15 | `test_e2e_m1.py::test_context_continues_between_requests` |
| 16 | `test_contract_profile.py::test_016_repeated_mentions_same_marker` |
| 17 | `test_final_gaps.py::test_017_same_person_different_cases_one_marker` |
| 18 | `test_final_gaps.py::test_018_new_context_restarts_numbering` |
| 19 | `test_fc_cycle.py::test_019_model_function_call_forwarded_with_ids` |
| 20 | `test_fc_cycle.py::test_function_call_output_anonymized_and_cycle_closes`, `::test_fc_items_anonymized_in_history` |
| 21 | `test_fc_cycle.py::test_019_model_function_call_forwarded_with_ids`, `::test_function_call_output_anonymized_and_cycle_closes` |
| 22 | `test_fc_cycle.py::test_function_call_output_anonymized_and_cycle_closes`, `tests/test_restore_stream.py::test_restore_json_structure` |
| 23 | `test_e2e_m1.py::test_inline_file_text_anonymized` |
| 24 | `test_file_pipeline.py::test_024_docx_pipeline_anonymized` |
| 25 | `test_file_pipeline.py::test_025_cp1251_file_through_pipeline`, `::test_025_utf16_file_through_pipeline` |
| 26, 27, 28 | `tests/test_api_files.py`, `tests/test_blocklist.py` |
| 29 | `test_file_pipeline.py::test_029_filename_and_metadata_not_leaked` |
| 30 | `test_e2e_m1.py::test_model_error_propagates`, `test_sse_errors.py::test_non_stream_failure_still_returns_502`, `tests/test_upstream_errors.py` (не-JSON и ответ без `output`) |
| 31 | `tests/test_blocklist.py::test_out_of_profile_fields_rejected`, `tests/test_profile_widening.py::test_state_and_identity_fields_still_rejected` |
| 32 | `tests/test_blocklist.py::test_store_true_message_explains_reason` |
| 33 | `test_contract_profile.py::test_033_malformed_json_rejected` |
| 34 | `test_e2e_m1.py::test_no_pii_leak_to_model`, `test_sse.py::test_stream_deltas_contain_markers_not_pii`, `test_sse_restore.py::test_stream_restore_function_call_arguments`, `tests/test_tool_texts.py` (описания функций и тексты схем) |
| 35 | `test_contract_profile.py::test_035_no_pii_in_service_logs`, `tests/test_log_scrubber.py` (дочерние логгеры и текст исключения) |
| 36 | `test_isolation_e2e.py::test_036_same_marker_different_users_different_values`, `::test_036_numbering_independent_across_conversations`, `::test_036_users_isolated_in_stream_mode_b` |
| 37 | `test_isolation_e2e.py::test_037_expired_ttl_marker_unknown_e2e` |

**Итог сверки: реестр 37/37 закрыт.**

## Подключение клиентским SDK (ТЗ п.10)

`test_sdk_protocol.py` — сервис проходит настоящим клиентом OpenAI SDK с
заменёнными `base_url` и ключом: обычный ответ (`test_sdk_create_returns_typed_response`),
поток (`test_sdk_stream_deltas_match_final_response`, `test_sdk_stream_restore_mode_b`),
цикл function calling (`test_sdk_function_call_round_trip`), второй ход диалога
с возвращённым прошлым ответом (`test_sdk_second_turn_with_echoed_output`).
Неверный ключ сервиса — `test_e2e_m1.py::test_wrong_service_key_rejected`.
Сценарий с настоящей моделью Kalitka — `tests/real/test_real_model.py`
(маркер `real`, запускается с ключами).

Замеры добавленной задержки и памяти — `eval/bench.py` (отчёт в stdout), сводка —
[docs/ml/benchmarks.md](../ml/benchmarks.md).

## Сверх реестра (добавлено при аудите 13.12.2026)

| Тема | Тесты |
|---|---|
| Обход окна модели: персона за 510-м токеном, склейка разрезанных сущностей, предел длины | `tests/test_ner_windowing.py`, `tests/test_ml_local.py` (ml) |
| Порог уверенности модели, кэш предсказаний | `tests/test_ner_windowing.py` |
| Режим `ANONGW_NER_SCOPE=full`: словарь правит границы персон, правила страхуют находки модели | `tests/test_hybrid.py` |
| Ответ модели проходит целиком: рассуждения, отказ, второе сообщение, неизвестный элемент | `tests/test_response_passthrough.py` |
| Параметры генерации, `strict`, история второго хода, понятные ошибки профиля | `tests/test_profile_widening.py`, `tests/test_blocklist.py` |
| ПДн в описаниях функций и схемах не уходят модели | `tests/test_tool_texts.py` |
| 40 000 значений в одном тексте; нумерация и повторы при пакетной записи | `tests/test_store_scale.py` |
| Маскировка логов для всех логгеров и текста исключений | `tests/test_log_scrubber.py` |
| Сервис не стартует без чекпойнта или torch | `tests/test_model_startup.py` |
| Внешняя модель ответила не объектом Responses API | `tests/test_upstream_errors.py` |
| Dev-метрика обучения считается с маской | `tests/test_bio_pipeline.py::test_masked_predictions_follow_label_mask` |
| Оценка: утечки и лишняя маскировка, участники без модели | `tests/test_select.py`, `tests/test_real_quality.py` |
| Страховка правил сверяет тип: телефон, подписанный моделью как документ, — тот же маркер | `tests/test_hybrid.py` |
| Свёртка вне цикла событий: во время длинного текста короткий запрос обслуживается | `tests/test_hybrid.py`, `eval/health_probe.py` (на живом сервисе) |
| Слово-тип документа вне спана, составные города, хранилище в памяти по протоколу | `tests/test_rules.py`, `tests/test_names_address.py`, `tests/test_contracts.py` |
| Один клиент к модели на всё время работы сервиса; закрытие ресурсов при выключении | `tests/test_upstream_connection.py`, `tests/test_ttl_review.py` |

## Сверх реестра (повторная сверка с ТЗ 14.12.2026)

| Тема | Тесты |
|---|---|
| Данные v5: `train_v5` и семь наборов контроля пересоздаются побайтово с фиксированными сидами; контрольные шаблоны не встречаются в обучении; размеры по ТЗ (≥ 100 примеров, ≥ 50 значений типа); чистые тексты без единой сущности; правила не срабатывают на чистых текстах; 60 файлов совпадают с датасетом | `tests/test_dataset_variety.py` |
| Горячая линия 8-800 — не персональный телефон, в любой записи; персональный номер рядом с ней находится | `tests/test_rules.py` |
| Границы находок модели: запятая и пробел снаружи, точка инициала внутри | `tests/test_ner_windowing.py` |
| Повторные упоминания в другой записи — один маркер: полное имя, фамилия, инициалы, одно имя, в любом падеже; однофамильцы не смешиваются; согласование переживает запрос; тысячи персон без полного перебора | `tests/test_person_links.py` |
| Сохранность чисел, структуры и связей при замене (ТЗ п.8): чистые тексты не тронуты, числа вне значений на месте, обратная подстановка возвращает значения (связанное упоминание — записью первого) | `tests/test_preservation.py` |
| Сверка токенизатора перед обучением: свой словарь проходит, чужой останавливает, BIO без отпечатка — предупреждение | `tests/test_tokenizer_guard.py` |
| Сравнение на нескольких наборах: сводка «выборка × участник», чистая выборка — ноль находок как цель | `tests/test_select.py` |
| Оценка на реальном документе: эталон читается из локального файла, без него — остановка | `tests/test_real_quality.py` |

Проверка README 14.12.2026 (команды быстрого старта выполнены буквально):

| Тема | Тесты |
|---|---|
| Ключ с кириллицей (заглушка из `.env.example`) отвергается при старте с именем переменной; набор тестов не зависит от `.env` машины | `tests/test_settings.py` |
| Маркер прошлого хода диалога — служебная лексема: не маркируется заново, спан, задевший его, режется по краю (подставной детектор и реальная модель) | `tests/test_person_links.py`, `tests/test_ml_local.py` |
| Модель на петлевом адресе (`localhost`, `127.0.0.1`, `::1`) — напрямую, минуя системный прокси; внешний адрес — по настройкам окружения | `tests/test_upstream_connection.py` |

Всего в наборе 392 теста: 327 unit, 60 интеграционных, 4 с моделью, 1 сценарий с реальной моделью.

## Требования к каждой проверке

1. Известные ПДн фиксируются в тесте как константы; после прогона — их отсутствие
   в `/__recorded` (payload и заголовки) и в захваченном логе.
2. Проверки реестра идентифицируются номером в имени теста
   (`test_034_no_pii_in_upstream_request`); позднейшие — по теме.
3. Реестр сверяется с фактическим набором тестов перед сдачей; эта сверка —
   таблица выше.
