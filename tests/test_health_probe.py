"""Unit: текст замера health_probe — в каждом предложении пять значений, размер — по токенам."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_probe_text_carries_five_values_per_sentence() -> None:
    from eval.health_probe import build_text

    text, secrets = build_text(3)

    # имя, телефон, почта и паспорт — по значению на предложение; адрес — пятое
    assert len(secrets) == 12
    assert all(secret in text for secret in secrets)
    assert text.count("Доставка: г. Воронеж, ул.") == 3
    # значения не повторяются между предложениями: повтор получил бы тот же маркер
    phones = [secret for secret in secrets if secret.startswith("+7")]
    assert len(set(phones)) == 3


def test_fit_count_stops_under_the_token_limit() -> None:
    from eval.health_probe import build_text, fit_count

    def tokenize(text: str) -> int:
        return len(text) // 10 + 1

    count, tokens = fit_count(tokenize, 1000)

    assert tokens <= 1000
    # следующее предложение за предел уже не влезает
    assert tokenize(build_text(count + 1)[0]) > 1000


def test_fit_count_keeps_at_least_one_sentence() -> None:
    from eval.health_probe import fit_count

    assert fit_count(lambda text: 10_000, 1) == (1, 10_000)
