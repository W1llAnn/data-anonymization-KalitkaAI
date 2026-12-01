"""Локальная BIO-модель для конвейера (Р2, финальный спринт).

Обёртка над чекпойнтом из eval/checkpoints (обучение — docs/training.md);
torch/transformers импортируются лениво: сервис без ANONGW_NER_MODEL_PATH
о них не знает вовсе. Спаны декодируются по первым сабтокенам слов — как
в eval/predict.py; уверенность спана — средняя вероятность его токенов,
спаны ниже ANONGW_NER_THRESHOLD отбрасываются.
"""

from __future__ import annotations

from typing import Any

from anongw.contracts import EntityType, Span

_ALLOWED_TYPES = frozenset({EntityType.PERSON, EntityType.ADDRESS})


class NerModel:
    """predict(text) → спаны PERSON/ADDRESS с уверенностью выше порога."""

    def __init__(self, model_path: str, threshold: float = 0.7) -> None:
        self._path = model_path
        self._threshold = threshold
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self._path)
        self._model = AutoModelForTokenClassification.from_pretrained(self._path)
        self._model.eval()
        torch.set_grad_enabled(False)

    def predict(self, text: str) -> list[Span]:
        self._ensure_loaded()
        import torch

        encoding = self._tokenizer(
            text, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=512
        )
        offsets = encoding.pop("offset_mapping")[0].tolist()
        word_ids = encoding.word_ids(0)
        logits = self._model(**encoding).logits[0]
        probabilities = torch.softmax(logits, dim=-1)

        spans: list[Span] = []
        open_type: EntityType | None = None
        open_start = open_end = -1
        open_probs: list[float] = []
        previous_word: int | None = None

        for position, word_id in enumerate(word_ids):
            if word_id is None:  # [CLS]/[SEP]/[PAD]
                continue
            token_start, token_end = offsets[position]
            top = probabilities[position].max(dim=0)
            confidence = float(top.values)
            label = str(self._model.config.id2label[int(top.indices)])
            word_first = word_id != previous_word

            if not word_first:
                # Сабтокен-продолжение слова расширяет открытый спан по символам
                if open_type is not None:
                    open_end = token_end
                previous_word = word_id
                continue

            # Новое слово: продолжение того же типа расширяет спан…
            if open_type is not None and label == f"I-{open_type.value}":
                open_end = token_end
                open_probs.append(confidence)
                previous_word = word_id
                continue

            # …иначе закрываем открытый спан и, если нужно, открываем новый
            if open_type is not None:
                spans.append(self._build(text, open_type, open_start, open_end, open_probs))
                open_type = None
            if label.startswith("B-") and label[2:] in _ALLOWED_TYPES:
                open_type = EntityType(label[2:])
                open_start, open_end, open_probs = token_start, token_end, [confidence]

            previous_word = word_id

        if open_type is not None:
            spans.append(self._build(text, open_type, open_start, open_end, open_probs))
        return spans

    def _build(
        self,
        text: str,
        entity_type: EntityType,
        start: int,
        end: int,
        span_probs: list[float],
    ) -> Span:
        return Span(start, end, entity_type, text[start:end])
