"""Сервис с включённой моделью не стартует без чекпойнта или torch (T-016).

Раньше оба отсутствия всплывали лениво — 500 на первом же запросе (образ
Docker без ml-зависимостей при ANONGW_NER_MODEL_PATH из compose).
"""

from __future__ import annotations

import sys
from importlib.abc import MetaPathFinder

import pytest

from anongw.app import create_app

pytestmark = pytest.mark.unit


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("ANONGW_MAPPING_DB_PATH", str(tmp_path / "mapping.db"))


class _NoTorch(MetaPathFinder):
    """torch «не установлен»: импорт и поиск спецификации оканчиваются неудачей."""

    def find_spec(self, name, path=None, target=None):  # noqa: ANN001
        if name == "torch":
            raise ModuleNotFoundError("No module named 'torch' (заблокировано в тесте)")
        return None


def _forget_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch как будто не ставился — даже если его уже импортировали другие тесты."""
    monkeypatch.setattr(sys, "meta_path", [_NoTorch(), *sys.meta_path])
    monkeypatch.setitem(sys.modules, "torch", None)


def test_missing_checkpoint_stops_startup(env, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    missing = tmp_path / "no-such-model"
    monkeypatch.setenv("ANONGW_NER_MODEL_PATH", str(missing))

    with pytest.raises(RuntimeError, match="ANONGW_NER_MODEL_PATH.*несуществующий"):
        create_app()


def test_model_without_torch_stops_startup(env, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    (tmp_path / "model").mkdir()
    monkeypatch.setenv("ANONGW_NER_MODEL_PATH", str(tmp_path / "model"))
    _forget_torch(monkeypatch)

    with pytest.raises(RuntimeError, match="зависимости модели не установлены.*torch"):
        create_app()


def test_app_without_model_needs_no_torch(env, monkeypatch: pytest.MonkeyPatch) -> None:
    _forget_torch(monkeypatch)

    app = create_app()

    assert app.state.ner_model is None
