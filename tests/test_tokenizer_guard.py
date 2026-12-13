"""Сверка токенизатора перед обучением: BIO-файлы должны быть размечены токенизатором модели.

В исходной линейке c2-v3 обучили на чужом BIO и получили F1 0.001 (на своём — 1.000).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval.bio import check_tokenizer, vocab_fingerprint

pytestmark = pytest.mark.unit


class FakeTokenizer:
    def __init__(self, vocab: dict[str, int]) -> None:
        self._vocab = vocab

    def get_vocab(self) -> dict[str, int]:
        return self._vocab


def write_meta(bio: Path, tokenizer: FakeTokenizer, name: str = "some/model") -> None:
    bio.mkdir(parents=True, exist_ok=True)
    meta = {"tokenizer": name, "vocab_sha1": vocab_fingerprint(tokenizer)}
    (bio / "meta.json").write_text(json.dumps(meta), encoding="utf-8")


def test_fingerprint_ignores_vocab_order_and_follows_content() -> None:
    first = vocab_fingerprint(FakeTokenizer({"a": 0, "b": 1}))
    assert first == vocab_fingerprint(FakeTokenizer({"b": 1, "a": 0}))
    assert first != vocab_fingerprint(FakeTokenizer({"a": 0, "c": 1}))


def test_own_tokenizer_passes_and_foreign_is_rejected(tmp_path: Path) -> None:
    own = FakeTokenizer({"a": 0, "b": 1})
    write_meta(tmp_path, own, "ai-forever/ruBert-base")

    check_tokenizer(tmp_path, own)  # тот же словарь — обучение разрешено

    with pytest.raises(SystemExit, match="ai-forever/ruBert-base.*Пересоберите"):
        check_tokenizer(tmp_path, FakeTokenizer({"a": 0, "c": 1}))


def test_bio_without_meta_only_warns(tmp_path: Path) -> None:
    """BIO старого образца — без отпечатка: обучение не блокируется."""
    check_tokenizer(tmp_path / "legacy", FakeTokenizer({"a": 0}))
