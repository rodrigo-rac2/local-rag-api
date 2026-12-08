"""Fast tests that need no model downloads: a tiny hashing encoder stands in for
Sentence Transformers and a stub stands in for the Llamafile LLM. The real models are
exercised by the end-to-end GitHub Actions workflow."""

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from webapp import main, vectordb


class HashingEncoder:
    """Bag-of-words vectors: enough for keyword-level similarity in tests."""

    dim = 64

    def get_sentence_embedding_dimension(self):
        return self.dim

    def _one(self, text):
        v = np.zeros(self.dim)
        for word in text.lower().replace(",", " ").replace(".", " ").split():
            v[hash(word) % self.dim] += 1
        return v / (np.linalg.norm(v) or 1)

    def encode(self, texts, **_):
        if isinstance(texts, str):
            return self._one(texts)
        return np.array([self._one(t) for t in texts])


class StubLLM:
    def __init__(self):
        self.prompts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, messages, **_):
        self.prompts.append(messages[0]["content"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Answer: Try the Malbec."))]
        )


@pytest.fixture
def client(monkeypatch):
    wines = vectordb.load_wines(limit=200)
    encoder, qdrant = HashingEncoder(), QdrantClient(":memory:")
    real_create = vectordb.create_vector_db
    monkeypatch.setattr(
        vectordb, "create_vector_db", lambda: real_create(encoder=encoder, client=qdrant, wines=wines)
    )
    llm = StubLLM()
    monkeypatch.setattr(main, "OpenAI", lambda **_: llm)
    with TestClient(main.app) as test_client:
        test_client.llm = llm
        yield test_client



def test_load_wines_returns_clean_dicts():
    wines = vectordb.load_wines(limit=10)
    assert len(wines) == 10
    assert {"name", "region", "variety", "rating", "notes"} <= set(wines[0])
    assert "grape" not in wines[0]


def test_startup_loads_embeddings_into_qdrant(client):
    assert client.get("/health").json()["documents"] == 200


def test_reuses_existing_collection():
    encoder, qdrant = HashingEncoder(), QdrantClient(":memory:")
    wines = vectordb.load_wines(limit=20)
    vectordb.create_vector_db(encoder=encoder, client=qdrant, wines=wines)
    calls = []
    encoder.encode = lambda *a, **k: calls.append(a)
    vectordb.create_vector_db(encoder=encoder, client=qdrant, wines=wines)
    assert calls == []  # nothing re-embedded


def test_ask_returns_answer_and_sources(client):
    r = client.post("/ask", json={"query": "Malbec from Mendoza, Argentina", "limit": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["response"] == "Try the Malbec."  # the echoed "Answer:" label is stripped
    assert len(body["sources"]) == 3
    # the retrieved wines are what the LLM sees as context
    assert body["sources"][0]["name"] in client.llm.prompts[0]


def test_ask_validates_input(client):
    assert client.post("/ask", json={"query": ""}).status_code == 422


def test_root_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 301 and r.headers["location"] == "/docs"
