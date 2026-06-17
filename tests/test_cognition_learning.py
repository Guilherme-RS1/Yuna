from __future__ import annotations

import importlib
import sys
import types


class _FakeEmbeddingFunction:
    def __init__(self, *args, **kwargs) -> None:
        pass


class _FakeCollection:
    def __init__(self) -> None:
        self.items: list[tuple[str, dict]] = []

    def count(self) -> int:
        return len(self.items)

    def get(self, limit: int, include: list[str]) -> dict:
        del include
        items = self.items[:limit]
        return {
            "documents": [doc for doc, _ in items],
            "metadatas": [meta for _, meta in items],
        }

    def query(self, query_texts: list[str], n_results: int) -> dict:
        del query_texts, n_results
        return {"distances": [[1.0]]}

    def add(self, documents: list[str], ids: list[str], metadatas: list[dict]) -> None:
        del ids
        self.items.extend(zip(documents, metadatas))


class _FakeClient:
    collection = _FakeCollection()

    def __init__(self, *args, **kwargs) -> None:
        pass

    def get_or_create_collection(self, *args, **kwargs) -> _FakeCollection:
        del args, kwargs
        return self.collection


def _install_chroma_stub() -> None:
    chromadb = types.ModuleType("chromadb")
    chromadb.PersistentClient = _FakeClient
    utils = types.ModuleType("chromadb.utils")
    embedding = types.ModuleType("chromadb.utils.embedding_functions")
    embedding.OllamaEmbeddingFunction = _FakeEmbeddingFunction
    sys.modules["chromadb"] = chromadb
    sys.modules["chromadb.utils"] = utils
    sys.modules["chromadb.utils.embedding_functions"] = embedding


def test_identity_context_filters_transient_general_fragments(tmp_path, monkeypatch) -> None:
    _install_chroma_stub()
    module = importlib.reload(importlib.import_module("yuna.cognition.identity"))
    monkeypatch.setattr(module, "_IDENTITY_CANDIDATES_PATH", tmp_path / "identity_candidates.json")

    module._identity_collection.items = [
        ("Bloco de notas", {"timestamp": 3, "category": "general"}),
        ("Yuna usa ironia leve quando esta confortavel", {"timestamp": 2, "category": "general"}),
        ("Citação exata de giria usada: Putz", {"timestamp": 1, "category": "language"}),
    ]

    context = module.get_identity_context()

    assert "Bloco de notas" not in context
    assert "Yuna usa ironia leve" in context
    assert "Putz" not in context


def test_identity_candidate_promotes_only_after_reinforcement(tmp_path, monkeypatch) -> None:
    _install_chroma_stub()
    module = importlib.reload(importlib.import_module("yuna.cognition.identity"))
    monkeypatch.setattr(module, "_IDENTITY_CANDIDATES_PATH", tmp_path / "identity_candidates.json")
    module._identity_collection.items = []

    assert module.save_identity_candidate("Yuna prefere respostas curtas", "preference") is False
    assert module._identity_collection.count() == 0

    assert module.save_identity_candidate("Yuna prefere respostas curtas", "preference") is True
    assert module._identity_collection.count() == 1


def test_lexicon_learns_explicit_definition_and_recalls_it(tmp_path, monkeypatch) -> None:
    from yuna.cognition import lexicon

    monkeypatch.setattr(lexicon, "_LEXICON_PATH", tmp_path / "lexicon.json")

    learned = lexicon.observe_language("Quando eu falar zunfla quero dizer bug pequeno que irrita.")
    context = lexicon.get_lexicon_context("essa zunfla voltou de novo")

    assert learned == 1
    assert "zunfla" in context
    assert "bug pequeno que irrita" in context
