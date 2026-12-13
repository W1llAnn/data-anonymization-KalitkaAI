"""Обход окна модели, порог уверенности и кэш предсказаний — на сценарной модели, без torch.

_Scripted подменяет токенизатор и счёт: метка токена задаётся его абсолютной
позицией, поэтому окна «видят» только свою часть текста — как настоящая модель.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from anongw.anonymizer.hybrid import HybridAnonymizer
from anongw.anonymizer.ner_model import NerModel
from anongw.contracts import EntityType, Span, UnsupportedInputError
from anongw.mapping.sqlite_store import SqliteMappingStore

pytestmark = pytest.mark.unit

OUTSIDE, B_PERSON, I_PERSON, B_ADDRESS, I_ADDRESS = range(5)
ID2LABEL = {
    OUTSIDE: "O",
    B_PERSON: "B-PERSON",
    I_PERSON: "I-PERSON",
    B_ADDRESS: "B-ADDRESS",
    I_ADDRESS: "I-ADDRESS",
}


class _Encoding(dict):
    def __init__(self, tokens: list[tuple[int, int]], words: list[int]) -> None:
        super().__init__(input_ids=list(range(len(tokens))), offset_mapping=tokens)
        self._words = words

    def word_ids(self) -> list[int]:
        return self._words


class _Tokenizer:
    """Слова через пробел; слово длиннее 6 знаков — два сабтокена."""

    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0

    def __call__(self, text: str, **_: bool) -> _Encoding:
        tokens: list[tuple[int, int]] = []
        words: list[int] = []
        for word_index, match in enumerate(re.finditer(r"\S+", text)):
            start, end = match.span()
            if end - start > 6:
                tokens += [(start, start + 3), (start + 3, end)]
                words += [word_index, word_index]
            else:
                tokens.append((start, end))
                words.append(word_index)
        return _Encoding(tokens, words)

    @staticmethod
    def num_special_tokens_to_add(pair: bool = False) -> int:
        return 2


class _Scripted(NerModel):
    def __init__(
        self,
        labels: dict[int, int],
        *,
        later_labels: dict[int, int] | None = None,
        confidence: dict[int, float] | None = None,
        threshold: float = 0.7,
        max_tokens: int | None = None,
    ) -> None:
        super().__init__("scripted", threshold=threshold, max_tokens=max_tokens)
        self._tokenizer = _Tokenizer()
        self._model = SimpleNamespace(config=SimpleNamespace(id2label=ID2LABEL))
        self._window = 510
        self._labels = labels
        self._later_labels = later_labels or {}
        self._confidence = confidence or {}
        self.windows: list[tuple[int, int]] = []

    def _score(self, token_ids, windows):  # type: ignore[no-untyped-def]
        scored = []
        for start, end, first, _ in windows:
            self.windows.append((start, end))
            labels = self._labels if first else self._labels | self._later_labels
            scored.append(
                (
                    [self._confidence.get(position, 0.99) for position in range(start, end)],
                    [labels.get(position, OUTSIDE) for position in range(start, end)],
                )
            )
        return scored


def _text(count: int) -> str:
    return " ".join(f"w{index}" for index in range(count))


def test_windows_overlap_and_start_on_word_boundary() -> None:
    model = _Scripted({})
    assert model._windows(1200, list(range(1200))) == [
        (0, 510, True, False),
        (446, 956, False, False),
        (892, 1200, False, True),
    ]
    # Слово длиной в 15 токенов лежит на границе — окно начинается после него
    word_ids = list(range(446)) + [445] * 15 + list(range(446, 1200 - 15))
    assert model._windows(1200, word_ids)[1] == (461, 971, False, False)
    assert _Scripted({})._windows(510, list(range(510))) == [(0, 510, True, True)]


def test_entity_beyond_model_window_is_found() -> None:
    parts = [f"w{index}" for index in range(600)]
    parts[560], parts[561] = "Иван", "Петров"
    text = " ".join(parts)
    model = _Scripted({560: B_PERSON, 561: I_PERSON})

    spans = model.predict(text)

    assert spans == [
        Span(
            text.index("Иван Петров"),
            text.index("Петров") + len("Петров"),
            EntityType.PERSON,
            "Иван Петров",
        )
    ]
    assert model.windows == [(0, 510), (446, 600)]


def test_entity_cut_by_both_window_edges_is_joined_whole() -> None:
    """Сущность длиннее перекрытия: в первом окне обрезана справа, во втором — слева."""
    labels = {440: B_ADDRESS, **{position: I_ADDRESS for position in range(441, 520)}}
    # Второе окно начинается внутри сущности и открывает её со своего первого слова
    later = {446: B_ADDRESS}
    text = _text(600)

    spans = _Scripted(labels, later_labels=later).predict(text)

    assert len(spans) == 1
    assert spans[0].entity_type is EntityType.ADDRESS
    assert spans[0].text == text[text.index("w440") : text.index("w520") - 1]


def test_piece_inside_whole_entity_is_dropped() -> None:
    """Второе окно открывает сущность с её середины — кусок внутри цельной находки не нужен."""
    labels = {440: B_ADDRESS, **{position: I_ADDRESS for position in range(441, 452)}}
    later = {446: B_ADDRESS, **{position: I_ADDRESS for position in range(447, 452)}}
    text = _text(600)

    spans = _Scripted(labels, later_labels=later).predict(text)

    assert [span.text for span in spans] == [text[text.index("w440") : text.index("w452") - 1]]


def test_neighbouring_entities_are_not_glued() -> None:
    """Конец одной сущности и начало другой по разные стороны границы окна."""
    labels = {505: B_PERSON, 506: I_PERSON, 512: B_ADDRESS}
    labels.update({position: I_ADDRESS for position in range(513, 516)})
    text = _text(600)

    spans = _Scripted(labels).predict(text)

    assert [span.entity_type for span in spans] == [EntityType.PERSON, EntityType.ADDRESS]
    assert spans[0].text == "w505 w506"
    assert spans[1].text == "w512 w513 w514 w515"


def test_subtokens_extend_span_to_whole_word() -> None:
    spans = _Scripted({0: B_PERSON}).predict("Иванову позвонили")

    assert spans == [Span(0, 7, EntityType.PERSON, "Иванову")]


def test_span_below_threshold_is_dropped() -> None:
    """Порог — к средней уверенности спана (ANONGW_NER_THRESHOLD)."""
    labels = {0: B_PERSON, 1: I_PERSON}
    confident = {0: 0.95, 1: 0.85}
    text = "Иван Петров позвонил"

    assert _Scripted(labels, confidence=confident).predict(text) == [
        Span(0, len("Иван Петров"), EntityType.PERSON, "Иван Петров")
    ]
    assert _Scripted(labels, confidence={0: 0.8, 1: 0.5}).predict(text) == []
    assert _Scripted(labels, confidence={0: 0.8, 1: 0.5}, threshold=0.6).predict(text)


def test_text_over_limit_is_rejected_not_truncated() -> None:
    with pytest.raises(UnsupportedInputError, match="1500 токенов"):
        _Scripted({}, max_tokens=1000).predict(_text(1500))
    assert _Scripted({}, max_tokens=1500).predict(_text(1500)) == []


def test_empty_text_has_no_spans() -> None:
    assert _Scripted({}).predict("") == []
    assert _Scripted({}).predict(" \n\t") == []


def test_span_edges_drop_adjacent_punctuation() -> None:
    """Модель захватила примыкающие знаки: значение без них — адрес перед запятой,
    тире перед словом реплики (на контроле «ул. …, д. 32, » давало утечку)."""
    text = "адрес: ул. Мира, 32, доверяю"
    labels = {1: B_ADDRESS, 2: I_ADDRESS, 3: I_ADDRESS}
    assert [span.text for span in _Scripted(labels).predict(text)] == ["ул. Мира, 32"]

    speech = _Scripted({0: B_PERSON, 1: I_PERSON}).predict("— пожалуйста")
    assert [span.text for span in speech] == ["пожалуйста"]


def test_span_keeps_initials_dot() -> None:
    """Точка после инициала — часть подписи: «Иванов И. И.» остаётся целиком, скобки нет."""
    labels = {0: B_PERSON, 2: I_PERSON, 3: I_PERSON}
    span = _Scripted(labels).predict("(Иванов И. И.)")[0]
    assert span.text == "Иванов И. И."
    assert span.start == 1


async def test_hybrid_counts_model_once_per_text(tmp_path) -> None:
    """Спаны текста нужны дважды за запрос (контекст и замена) — модель вызывается один раз."""

    class Counting:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, text: str) -> list[Span]:
            self.calls += 1
            return [Span(0, 13, EntityType.PERSON, "Гурам Патарая")]

    predictor = Counting()
    anonymizer = HybridAnonymizer(SqliteMappingStore(str(tmp_path / "m.db")), predictor)
    text = "Гурам Патарая написал"

    assert len(anonymizer.spans(text)) == 1
    result = await anonymizer.anonymize(text, user_id="u1", context_id="c1")

    assert result.text == "PERSON_1 написал"
    assert predictor.calls == 1
