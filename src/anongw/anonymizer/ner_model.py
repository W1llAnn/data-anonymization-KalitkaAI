"""Локальная BIO-модель для конвейера (Р2, финальный спринт).

Обёртка над чекпойнтом (models/pii-v2; обучение — docs/training.md);
torch/transformers импортируются лениво: сервис без ANONGW_NER_MODEL_PATH
о них не знает вовсе. Спаны декодируются по первым сабтокенам слов — как
в eval/predict.py; уверенность спана — средняя вероятность его токенов,
спаны ниже ANONGW_NER_THRESHOLD отбрасываются. Модель отвечает за все пять
типов, которыми её обучили; какие из них брать в конвейер — решает
HybridAnonymizer (ANONGW_NER_SCOPE).

Текст длиннее окна модели обходится окнами с перекрытием: окно — вход модели
целиком (512 позиций вместе со спецтокенами, как max_length при обучении),
следующее начинается на границе слова за _STRIDE токенов до конца
предыдущего. Сущность, разрезанная границей окна, целиком видна хотя бы в
одном окне, её части по разрезу склеиваются. Текст длиннее max_tokens
отклоняется ошибкой до модели: молча обрезать нельзя — за окном текст уходил
бы наружу открытым.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anongw.contracts import EntityType, Span, UnsupportedInputError

_STRIDE = 64  # перекрытие соседних окон (в токенах текста)
_BATCH = 8  # окон за один проход модели
_FALLBACK_WINDOW = 512  # если в конфиге модели нет max_position_embeddings

# Значение не начинается с пробела, тире или скобки и не заканчивается пробелом или знаком
# («адрес: ул. Ленина, 5, доверяю» — запятая в спан не входит). Точка в конце остаётся
# у инициалов: «Иванов И. И.»
_LEADING = " \t\r\n\u00a0([«\"'—–-"
_TRAILING = " \t\r\n\u00a0,.;:!?)]»\"'"
_INITIAL_DOT = re.compile(r"[А-ЯЁA-Z]\.(?=[)\]»\"']*$)")

_Window = tuple[int, int, bool, bool]  # начало, конец (в токенах), первое, последнее


@dataclass
class _Finding:
    """Находка одного окна: спан в координатах текста и сведения для склейки."""

    entity_type: EntityType
    start: int
    end: int
    probs: dict[int, float]  # позиция токена → уверенность (без дублей перекрытия)
    cut_left: bool = False  # сущность началась до окна
    cut_right: bool = False  # сущность продолжается после окна

    @property
    def cut(self) -> bool:
        return self.cut_left or self.cut_right


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    """Границы значения без примыкающих пробелов и знаков, захваченных моделью."""
    value = text[start:end]
    left = len(value) - len(value.lstrip(_LEADING))
    right = len(value.rstrip(_TRAILING))
    dot = _INITIAL_DOT.search(value)
    if dot:  # точка инициала остаётся, закрывающая скобка после неё — нет
        right = dot.end()
    return start + left, start + right


def _close(
    entity_type: EntityType,
    start: int,
    end: int,
    probs: dict[int, float],
    first_token: int,
    last_token: int,
    window: _Window,
) -> _Finding:
    window_start, window_end, first, last = window
    return _Finding(
        entity_type,
        start,
        end,
        probs,
        cut_left=not first and first_token == window_start,
        cut_right=not last and last_token == window_end - 1,
    )


class NerModel:
    """predict(text) → спаны всех пяти типов с уверенностью выше порога."""

    def __init__(
        self, model_path: str, threshold: float = 0.7, max_tokens: int | None = None
    ) -> None:
        self._path = model_path
        self._threshold = threshold
        self._max_tokens = max_tokens
        self._tokenizer: Any = None
        self._model: Any = None
        self._with_token_types = False
        self._window = _FALLBACK_WINDOW - 2

    def load(self) -> None:
        """Загрузить модель сейчас, а не при первом запросе (старт сервиса)."""
        self._ensure_loaded()

    def check_available(self) -> None:
        """Проверка при старте сервиса: чекпойнт на месте, зависимости установлены.

        С ленивой загрузкой отсутствие torch всплывало бы 500 на первом же запросе.
        """
        if not Path(self._path).is_dir():
            raise RuntimeError(
                f"ANONGW_NER_MODEL_PATH указывает на несуществующий каталог: {self._path}"
            )
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Задан ANONGW_NER_MODEL_PATH, но зависимости модели не установлены "
                '(нужны torch и transformers: pip install -e ".[ml]", '
                "для образа Docker — сборка с ml)"
            ) from exc

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self._path)
        self._model = AutoModelForTokenClassification.from_pretrained(self._path)
        self._model.eval()
        self._with_token_types = (
            "token_type_ids" in inspect.signature(self._model.forward).parameters
        )
        # Окно — вход целиком вместе со спецтокенами (как max_length при обучении);
        # токенов текста в нём на два меньше
        self._window = getattr(
            self._model.config, "max_position_embeddings", _FALLBACK_WINDOW
        ) - self._tokenizer.num_special_tokens_to_add(pair=False)

    def count_tokens(self, text: str) -> int:
        """Число токенов текста — так же, как их считает predict (предел длины)."""
        self._ensure_loaded()
        return len(self._tokenizer(text, add_special_tokens=False)["input_ids"])

    def predict(self, text: str) -> list[Span]:
        self._ensure_loaded()

        encoding = self._tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        token_ids = encoding["input_ids"]
        if self._max_tokens is not None and len(token_ids) > self._max_tokens:
            raise UnsupportedInputError(
                f"Текст слишком длинный для локальной модели: {len(token_ids)} токенов "
                f"при пределе {self._max_tokens} (ANONGW_NER_MAX_TOKENS). "
                "Передайте текст меньшими частями: обрезать его сервис не может"
            )
        if not token_ids:
            return []

        offsets = encoding["offset_mapping"]
        word_ids = encoding.word_ids()
        windows = self._windows(len(token_ids), word_ids)
        findings: list[_Finding] = []
        for batch_start in range(0, len(windows), _BATCH):
            batch = windows[batch_start : batch_start + _BATCH]
            for window, (confidences, label_ids) in zip(
                batch, self._score(token_ids, batch), strict=True
            ):
                findings.extend(self._decode(offsets, word_ids, confidences, label_ids, window))
        return self._collect(text, findings)

    def _windows(self, total: int, word_ids: list[int | None]) -> list[_Window]:
        """Окна с перекрытием; каждое, кроме первого, начинается на границе слова."""
        windows: list[_Window] = []
        start = 0
        while True:
            end = min(start + self._window, total)
            windows.append((start, end, start == 0, end == total))
            if end >= total:
                return windows
            start = end - _STRIDE
            while start < end and word_ids[start] == word_ids[start - 1]:
                start += 1

    def _score(
        self, token_ids: list[int], windows: list[_Window]
    ) -> list[tuple[list[float], list[int]]]:
        """Уверенность и номер метки лучшего класса для каждого токена окна."""
        import torch

        tokenizer = self._tokenizer
        length = max(end - start for start, end, _, _ in windows) + 2
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        rows: list[list[int]] = []
        masks: list[list[int]] = []
        for start, end, _, _ in windows:
            ids = [tokenizer.cls_token_id, *token_ids[start:end], tokenizer.sep_token_id]
            rows.append(ids + [pad] * (length - len(ids)))
            masks.append([1] * len(ids) + [0] * (length - len(ids)))
        inputs: dict[str, Any] = {
            "input_ids": torch.tensor(rows),
            "attention_mask": torch.tensor(masks),
        }
        if self._with_token_types:
            inputs["token_type_ids"] = torch.zeros((len(windows), length), dtype=torch.long)
        # Без графа вычислений: градиенты не нужны, а режим потока на неё не влияет
        with torch.inference_mode():
            best = self._model(**inputs).logits.softmax(dim=-1).max(dim=-1)
        return [
            (
                best.values[index, 1 : 1 + end - start].tolist(),
                best.indices[index, 1 : 1 + end - start].tolist(),
            )
            for index, (start, end, _, _) in enumerate(windows)
        ]

    def _decode(
        self,
        offsets: list[tuple[int, int]],
        word_ids: list[int | None],
        confidences: list[float],
        label_ids: list[int],
        window: _Window,
    ) -> list[_Finding]:
        """BIO-декодировка одного окна: метка первого сабтокена слова, как при обучении."""
        start, end, _, _ = window
        findings: list[_Finding] = []
        open_type: EntityType | None = None
        open_start = open_end = -1
        open_probs: dict[int, float] = {}
        open_first = open_last = -1

        for position in range(start, end):
            label = str(self._model.config.id2label[label_ids[position - start]])
            token_start, token_end = offsets[position]
            if token_start == token_end:
                continue  # токен нулевой ширины (символ, снятый нормализатором)
            word_first = position == start or word_ids[position] != word_ids[position - 1]

            if not word_first:
                # Сабтокен-продолжение слова расширяет открытый спан по символам
                if open_type is not None:
                    open_end = token_end
                    open_last = position
                continue

            # Новое слово: продолжение того же типа расширяет спан…
            if open_type is not None and label == f"I-{open_type.value}":
                open_end = token_end
                open_probs[position] = confidences[position - start]
                open_last = position
                continue

            # …иначе закрываем открытый спан и, если нужно, открываем новый
            if open_type is not None:
                assert open_first >= 0 and open_last >= 0
                findings.append(
                    _close(
                        open_type, open_start, open_end, open_probs, open_first, open_last, window
                    )
                )
                open_type = None
            if label.startswith("B-"):
                try:
                    open_type = EntityType(label[2:])
                except ValueError:
                    continue  # метка вне пяти типов сервиса
                open_start, open_end = token_start, token_end
                open_probs = {position: confidences[position - start]}
                open_first = open_last = position

        if open_type is not None:
            assert open_first >= 0 and open_last >= 0
            findings.append(
                _close(open_type, open_start, open_end, open_probs, open_first, open_last, window)
            )
        return findings

    def _collect(self, text: str, findings: list[_Finding]) -> list[Span]:
        """Склейка находок окон → спаны текста.

        Цельная находка главнее разрезанной: часть сущности, целиком лежащая
        внутри цельной находки того же типа, отбрасывается. Остальные части
        объединяются с пересекающимися находками того же типа — так сущность,
        разрезанная границей окна, собирается целиком. Пересечение разных
        типов остаётся за более длинной находкой.
        """
        whole = [finding for finding in findings if not finding.cut]
        pieces = [
            finding
            for finding in findings
            if finding.cut
            and not any(
                other.entity_type == finding.entity_type
                and other.start <= finding.start
                and finding.end <= other.end
                for other in whole
            )
        ]
        accepted: list[_Finding] = []
        for finding in sorted(whole + pieces, key=lambda item: (item.start, -item.end, item.cut)):
            if accepted and finding.start < accepted[-1].end:
                previous = accepted[-1]
                if finding.entity_type == previous.entity_type:
                    accepted[-1] = _Finding(
                        finding.entity_type,
                        min(previous.start, finding.start),
                        max(previous.end, finding.end),
                        previous.probs | finding.probs,
                        previous.cut_left and finding.cut_left,
                        previous.cut_right and finding.cut_right,
                    )
                elif finding.end - finding.start > previous.end - previous.start:
                    accepted[-1] = finding
                continue
            accepted.append(finding)

        spans: list[Span] = []
        for item in accepted:
            start, end = _trimmed(text, item.start, item.end)
            span = self._build(text, item.entity_type, start, end, item.probs.values())
            if span is not None:
                spans.append(span)
        return spans

    def _build(
        self,
        text: str,
        entity_type: EntityType,
        start: int,
        end: int,
        span_probs: Iterable[float],
    ) -> Span | None:
        """Спан ниже порога (средняя уверенность его токенов) не возвращается; пустой — тоже."""
        if start >= end:
            return None
        confidences = list(span_probs)
        if not confidences or sum(confidences) / len(confidences) < self._threshold:
            return None
        return Span(start, end, entity_type, text[start:end])
