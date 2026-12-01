"""Unit: логика сравнения участников (Р2 К2, span-метрики и цели ТЗ)."""

from __future__ import annotations

import pytest
from eval.select import meets_targets, span_prf

pytestmark = pytest.mark.unit


def test_span_prf_perfect() -> None:
    gold = [(0, 10, "PERSON"), (20, 35, "PHONE")]
    metrics = span_prf(gold, list(gold))

    assert metrics["PERSON"]["f1"] == 1.0
    assert metrics["PHONE"]["support"] == 1
    assert metrics["macro"]["f1"] == 1.0


def test_span_prf_counts_errors() -> None:
    gold = [(0, 10, "PERSON"), (20, 35, "PHONE")]
    found = [(0, 10, "PERSON"), (20, 30, "PHONE")]  # PHONE границы неверные

    metrics = span_prf(gold, found)

    assert metrics["PHONE"]["precision"] == 0.0  # найденный спан не совпал
    assert metrics["PHONE"]["recall"] == 0.0
    assert metrics["macro"]["f1"] < 1.0


def test_meets_targets_pass_and_fail() -> None:
    good = {
        "macro": {"precision": 0.95, "recall": 0.96, "f1": 0.95},
        "PERSON": {"precision": 1.0, "recall": 0.99, "f1": 1.0, "support": 10},
        "ADDRESS": {"precision": 0.9, "recall": 0.9, "f1": 0.9, "support": 5},
    }
    assert meets_targets(good)

    weak_address = {
        "macro": {"precision": 0.95, "recall": 0.96, "f1": 0.95},
        "PERSON": {"precision": 1.0, "recall": 0.99, "f1": 1.0, "support": 10},
        "ADDRESS": {"precision": 0.9, "recall": 0.85, "f1": 0.87, "support": 5},
    }
    assert not meets_targets(weak_address)  # recall по типу < 90%

    weak_overall = {
        "macro": {"precision": 0.89, "recall": 0.96, "f1": 0.92},
        "PERSON": {"precision": 0.89, "recall": 0.96, "f1": 0.92, "support": 10},
    }
    assert not meets_targets(weak_overall)  # precision macro < 90%
