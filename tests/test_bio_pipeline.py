"""Проверки BIO-конвейера: метрики спанов и кодирование примеров (Р2, неделя 4)."""

from __future__ import annotations

import pytest
from eval.bio import LABEL2ID, LABELS
from eval.metrics import extract_spans, span_metrics

pytestmark = pytest.mark.unit


def test_labels_schema() -> None:
    # O + B/I × 5 типов = 11 меток, порядок фиксирован (id меток модели)
    assert LABELS[0] == "O"
    assert len(LABELS) == 11
    assert LABEL2ID["B-PERSON"] < LABEL2ID["I-PERSON"] < LABEL2ID["B-PHONE"]


def test_extract_spans_assembles_and_breaks() -> None:
    b, i = LABEL2ID["B-PERSON"], LABEL2ID["I-PERSON"]
    o, phone = LABEL2ID["O"], LABEL2ID["B-PHONE"]

    spans = extract_spans([o, b, i, i, o, phone, -100])

    # -100 прозрачен: открытый спан закрывается на EOF (end = len последовательности)
    assert spans == [(1, 4, "PERSON"), (5, 7, "PHONE")]


def test_extract_spans_masked_subtokens_do_not_break_span() -> None:
    """Регресс: «2358 № 351947» — цифры дают много сабтокенов с -100;
    спан продолжается через маскированные позиции (Р2, real ДКП)."""
    b_doc, i_doc = LABEL2ID["B-DOC_ID"], LABEL2ID["I-DOC_ID"]
    o = LABEL2ID["O"]

    # O B(-100 — продолжение слова) I(-100) I(-100) O
    spans = extract_spans([o, b_doc, -100, i_doc, -100, i_doc, o])

    assert spans == [(1, 6, "DOC_ID")]


def test_extract_spans_i_without_b_is_ignored() -> None:
    i = LABEL2ID["I-PERSON"]
    assert extract_spans([i, i, LABEL2ID["O"]]) == []


def test_span_metrics_perfect_prediction() -> None:
    truth = [[LABEL2ID["B-PERSON"], LABEL2ID["I-PERSON"], LABEL2ID["O"]]]
    metrics = span_metrics(truth, [list(truth[0])])

    assert metrics["PERSON"]["f1"] == 1.0
    assert metrics["macro"]["f1"] == 1.0


def test_span_metrics_counts_fp_and_fn() -> None:
    truth = [[LABEL2ID["B-PERSON"], LABEL2ID["O"], LABEL2ID["B-EMAIL"]]]
    prediction = [[LABEL2ID["B-PERSON"], LABEL2ID["O"], LABEL2ID["B-PHONE"]]]

    metrics = span_metrics(truth, prediction)

    assert metrics["PERSON"] == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1}
    assert metrics["EMAIL"]["support"] == 1
    assert metrics["EMAIL"]["recall"] == 0.0  # пропущенная сущность
    assert metrics["PHONE"]["precision"] == 0.0  # ложное срабатывание
    assert 0 < metrics["macro"]["f1"] < 1
