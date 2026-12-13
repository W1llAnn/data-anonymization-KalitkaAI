"""ML-проверки (только локально: pytest -m ml; в CI не запускаются).

Файл без модульного маркера unit — маркеры не наследуются, и `pytest -m unit`
не затягивает тесты, требующие torch/transformers (в CI эти пакеты не ставятся).
Нужны чекпойнт models/rub-v1 и torch (pip install -e ".[ml]"); без них — пропуск.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from anongw.contracts import EntityType

pytestmark = pytest.mark.ml

_CHECKPOINT = Path(__file__).resolve().parents[1] / "models" / "rub-v1"
_requires_ml = pytest.mark.skipif(
    not _CHECKPOINT.is_dir() or importlib.util.find_spec("torch") is None,
    reason='нужны чекпойнт models/rub-v1 и torch (pip install -e ".[ml]")',
)
_FILLER = "Стороны подтвердили, что ознакомлены с условиями договора и принимают их. " * 80


@_requires_ml
def test_encode_example_first_subtoken_only() -> None:
    """Первый сабтокен слова — B/I, продолжения — -100, спецтокены — -100."""
    from eval.bio import LABEL2ID, encode_example
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(_CHECKPOINT))
    text = "Ивану Петрову звонили"
    entities = [{"start": 0, "end": 13, "entity_type": "PERSON", "text": "Ивану Петрову"}]

    encoded = encode_example(text, entities, tokenizer)

    assert encoded["input_ids"][0] == tokenizer.cls_token_id  # [CLS]
    assert encoded["labels"][0] == -100
    assert encoded["labels"][-1] == -100  # [SEP]
    labeled = [label for label in encoded["labels"] if label > 0]
    assert all(label in (LABEL2ID["B-PERSON"], LABEL2ID["I-PERSON"]) for label in labeled)
    assert LABEL2ID["B-PERSON"] in labeled


@_requires_ml
async def test_real_checkpoint_via_hybrid(tmp_path) -> None:
    """Реальный чекпойнт через гибрид: известное имя находится и анонимизируется."""
    from anongw.anonymizer.hybrid import HybridAnonymizer
    from anongw.anonymizer.ner_model import NerModel
    from anongw.mapping.sqlite_store import SqliteMappingStore

    store = SqliteMappingStore(str(tmp_path / "m.db"))
    anonymizer = HybridAnonymizer(store, NerModel(str(_CHECKPOINT), threshold=0.7))
    result = await anonymizer.anonymize(
        "Иван Петров передал документы", user_id="u1", context_id="c1"
    )

    assert "PERSON_1" in result.text
    assert "Иван Петров" not in result.text


@_requires_ml
async def test_person_beyond_model_window_is_anonymized(tmp_path) -> None:
    """Персона за 510-м токеном: окно модели больше не обрезает текст."""
    from anongw.anonymizer.hybrid import HybridAnonymizer
    from anongw.anonymizer.ner_model import NerModel
    from anongw.mapping.sqlite_store import SqliteMappingStore

    text = _FILLER + "Подпись: Сергей Козлов."
    model = NerModel(str(_CHECKPOINT))
    model.load()
    tokens = model._tokenizer(text, add_special_tokens=False)["input_ids"]
    assert len(tokens) > 900  # точно длиннее одного окна
    anonymizer = HybridAnonymizer(SqliteMappingStore(str(tmp_path / "m.db")), model)

    result = await anonymizer.anonymize(text, user_id="u1", context_id="c1")

    assert result.text == _FILLER + "Подпись: PERSON_1."
    assert [marker.original_value for marker in result.markers] == ["Сергей Козлов"]
    assert model.predict(text)[-1].entity_type is EntityType.PERSON
