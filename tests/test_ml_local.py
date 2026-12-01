"""ML-проверки (только локально: pytest -m ml; в CI не запускаются).

Файл без модульного маркера unit — маркеры не наследуются, и `pytest -m unit`
не затягивает тесты, требующие torch/transformers (в CI эти пакеты не ставятся).
"""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.ml


def test_encode_example_first_subtoken_only() -> None:
    """Первый сабтокен слова — B/I, продолжения — -100, спецтокены — -100."""
    from eval.bio import LABEL2ID, encode_example
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("cointegrated/rubert-tiny2")
    text = "Ивану Петрову звонили"
    entities = [{"start": 0, "end": 13, "entity_type": "PERSON", "text": "Ивану Петрову"}]

    encoded = encode_example(text, entities, tokenizer)

    assert encoded["input_ids"][0] == tokenizer.cls_token_id  # [CLS]
    assert encoded["labels"][0] == -100
    assert encoded["labels"][-1] == -100  # [SEP]
    labeled = [label for label in encoded["labels"] if label > 0]
    assert all(label in (LABEL2ID["B-PERSON"], LABEL2ID["I-PERSON"]) for label in labeled)
    assert LABEL2ID["B-PERSON"] in labeled


async def test_real_c1_checkpoint_via_hybrid(tmp_path) -> None:
    """Реальный чекпойнт C1 через гибрид: известное имя находится и анонимизируется."""
    from anongw.anonymizer.hybrid import HybridAnonymizer
    from anongw.anonymizer.ner_model import NerModel
    from anongw.mapping.sqlite_store import SqliteMappingStore

    store = SqliteMappingStore(str(tmp_path / "m.db"))
    anonymizer = HybridAnonymizer(store, NerModel("eval/checkpoints/c1/best", threshold=0.7))
    result = await anonymizer.anonymize(
        "Иван Петров передал документы", user_id="u1", context_id="c1"
    )

    assert "PERSON_1" in result.text
    assert "Иван Петров" not in result.text
