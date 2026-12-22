"""Integration tests: isolated in-memory SQLite, temp FAISS/upload dirs, fake embedder, mocked OpenRouter."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import Settings  # noqa: E402
from app.db.session import get_db, init_db, make_engine  # noqa: E402
from app.services.rag_service import (  # noqa: E402
    REWRITE_PROMPT,
    RAGService,
    build_system_prompt,
    get_rag_service,
    split_text,
)
from main import app  # noqa: E402

ATTENTION_TEXT = (
    "Self-attention lets every token in a transformer attend to every other token. "
    "Transformers replace recurrence with self-attention layers and positional encodings."
)
CNN_TEXT = (
    "Convolutional networks learn spatial filters for image classification. "
    "Pooling layers reduce resolution while convolutional kernels detect edges."
)
REWRITTEN_QUERY = "limitations of self-attention in transformers"
LLM_ANSWER = "Self-attention relates all tokens to each other (Attention Study, p. 1)."


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder, so tests never download a model."""

    DIM = 256

    def get_sentence_embedding_dimension(self) -> int:
        return self.DIM

    def encode(self, texts, **_kwargs) -> np.ndarray:
        out = np.zeros((len(texts), self.DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % self.DIM] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)


def make_pdf(pages: list[str], title: str | None = None) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 545, 790), text, fontsize=11)
    if title:
        doc.set_metadata({"title": title})
    data = doc.tobytes()
    doc.close()
    return data


def upload(client: TestClient, data: bytes, name: str = "paper.pdf"):
    return client.post("/api/v1/papers/upload", files={"file": (name, data, "application/pdf")})


@pytest.fixture()
def env(tmp_path):
    llm_requests: list[dict] = []

    def openrouter_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        llm_requests.append({"url": str(request.url), "headers": dict(request.headers), "json": body})
        if body["messages"][0]["content"] == REWRITE_PROMPT:
            return httpx.Response(200, json={"choices": [{"message": {"content": REWRITTEN_QUERY}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": LLM_ANSWER}}]})

    settings = Settings(
        DATABASE_URL="sqlite://",
        OPENROUTER_API_KEY="test-key",
        OPENROUTER_MODEL="test/model",
        UPLOAD_DIR=tmp_path / "uploads",
        FAISS_INDEX_PATH=tmp_path / "faiss" / "index.faiss",
        SIMILARITY_THRESHOLD=0.1,
        TOP_K=3,
        ASSISTANT_NAME="Sage",
    )
    service = RAGService(
        settings,
        embedder=FakeEmbedder(),
        client_factory=lambda: httpx.AsyncClient(transport=httpx.MockTransport(openrouter_handler)),
    )
    engine = make_engine(settings.DATABASE_URL)
    init_db(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_rag_service] = lambda: service
    yield {"client": TestClient(app), "service": service, "settings": settings, "llm": llm_requests}
    app.dependency_overrides.clear()
    engine.dispose()


# ----------------------------------------------------------------------- unit: chunking
def test_split_text_respects_size_overlap_and_sentences():
    sentences = [f"Sentence number {i} discusses neural retrieval." for i in range(60)]
    chunks = split_text(" ".join(sentences), chunk_size=800, overlap=150)

    assert len(chunks) > 1
    assert all(len(c) <= 800 for c in chunks)
    assert all(c.endswith(".") for c in chunks)  # sentences stay intact
    for a, b in zip(chunks, chunks[1:]):
        shared = {s.rstrip(".") for s in a.split(". ")} & {s.rstrip(".") for s in b.split(". ")}
        assert shared, "consecutive chunks should overlap"


def test_split_text_handles_empty_and_long_unbroken_text():
    assert split_text("   ") == []
    assert all(len(c) <= 800 for c in split_text("x" * 3000))


# ----------------------------------------------------------------------- ingestion
def test_upload_ingests_pdf_and_persists_index(env):
    client, service = env["client"], env["service"]
    response = upload(client, make_pdf([ATTENTION_TEXT, CNN_TEXT], title="Attention Study"), "attention.pdf")

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["paper"]["title"] == "Attention Study"
    assert body["paper"]["total_pages"] == 2
    assert body["paper"]["chunk_count"] == body["chunks_indexed"] >= 2
    assert service.index_size == body["chunks_indexed"]
    assert Path(env["settings"].FAISS_INDEX_PATH).exists()
    assert any(Path(env["settings"].UPLOAD_DIR).glob("*attention.pdf"))

    reloaded = RAGService(env["settings"], embedder=FakeEmbedder())
    assert reloaded.index_size == service.index_size


def test_duplicate_upload_is_rejected(env):
    client = env["client"]
    data = make_pdf([ATTENTION_TEXT], title="Attention Study")
    assert upload(client, data).status_code == 201
    duplicate = upload(client, data, "renamed.pdf")
    assert duplicate.status_code == 409
    assert len(client.get("/api/v1/papers").json()) == 1


def test_invalid_uploads_are_rejected(env):
    client = env["client"]
    assert upload(client, b"definitely not a pdf").status_code == 400
    assert upload(client, make_pdf([ATTENTION_TEXT]), "notes.txt").status_code == 400
    assert upload(client, b"").status_code == 400
    assert env["service"].index_size == 0


def test_pdf_without_text_is_rejected(env):
    blank = fitz.open()
    blank.new_page()
    data = blank.tobytes()
    blank.close()
    assert upload(env["client"], data).status_code == 422


def test_list_get_and_missing_paper(env):
    client = env["client"]
    paper_id = upload(client, make_pdf([ATTENTION_TEXT], title="Attention Study")).json()["paper"]["id"]

    assert [p["id"] for p in client.get("/api/v1/papers").json()] == [paper_id]
    assert client.get(f"/api/v1/papers/{paper_id}").json()["title"] == "Attention Study"
    assert client.get("/api/v1/papers/9999").status_code == 404


# ----------------------------------------------------------------------- RAG
def test_ask_retrieves_evidence_and_calls_mocked_openrouter(env):
    client = env["client"]
    upload(client, make_pdf([ATTENTION_TEXT, CNN_TEXT], title="Attention Study"))

    response = client.post("/api/v1/rag/ask", json={"question": "How does self-attention work in transformers?"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == LLM_ANSWER
    assert body["model"] == "test/model"
    top = body["citations"][0]
    assert top["paper_title"] == "Attention Study"
    assert top["page_number"] == 1
    assert isinstance(top["chunk_id"], int)

    assert len(env["llm"]) == 1
    sent = env["llm"][0]
    assert sent["url"].endswith("/chat/completions")
    assert sent["headers"]["authorization"] == "Bearer test-key"
    assert sent["json"]["messages"][0] == {"role": "system", "content": build_system_prompt("Sage")}
    assert "warm" in sent["json"]["messages"][0]["content"]
    user_prompt = sent["json"]["messages"][1]["content"]
    assert 'Paper: "Attention Study"' in user_prompt
    assert "Page 1" in user_prompt
    assert "self-attention" in user_prompt.lower()


def test_ask_without_relevant_evidence_still_answers_in_character(env):
    client = env["client"]
    upload(client, make_pdf([ATTENTION_TEXT], title="Attention Study"))

    body = client.post("/api/v1/rag/ask", json={"question": "zebra banana volcano"}).json()

    assert body["answer"] == LLM_ANSWER
    assert body["citations"] == []
    assert len(env["llm"]) == 1
    prompt = env["llm"][0]["json"]["messages"][-1]["content"]
    assert "no relevant excerpts" in prompt
    assert '"Attention Study"' in prompt  # the persona still knows what is in the library


def test_follow_up_is_rewritten_and_history_is_sent(env):
    client = env["client"]
    upload(client, make_pdf([ATTENTION_TEXT, CNN_TEXT], title="Attention Study"))
    history = [
        {"role": "user", "content": "Tell me about transformers"},
        {"role": "assistant", "content": "Transformers rely on self-attention."},
    ]

    body = client.post("/api/v1/rag/ask", json={"question": "what about its limitations?", "history": history}).json()

    assert body["answer"] == LLM_ANSWER
    rewrite_call, answer_call = env["llm"]
    assert rewrite_call["json"]["messages"][0]["content"] == REWRITE_PROMPT
    messages = answer_call["json"]["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "Tell me about transformers"
    assert messages[-1]["content"].count("what about its limitations?") == 1
    assert body["citations"][0]["page_number"] == 1  # retrieved with the rewritten query


def test_broad_question_pulls_in_overview_chunks(env):
    client = env["client"]
    upload(client, make_pdf([ATTENTION_TEXT, CNN_TEXT], title="Attention Study"))

    body = client.post("/api/v1/rag/ask", json={"question": "Please summarize this paper"}).json()

    assert any(c["kind"] == "overview" for c in body["citations"])
    prompt = env["llm"][-1]["json"]["messages"][-1]["content"]
    assert "Self-attention lets every token" in prompt
    assert "Convolutional networks learn spatial filters" in prompt


def test_neighbouring_chunks_are_added_around_a_hit(env):
    client = env["client"]
    words = [chr(97 + i % 26) * 3 + chr(97 + i // 26) * 2 for i in range(40)]
    page = " ".join(f"Module {w} handles stage {w} processing duties." for w in words)
    upload(client, make_pdf([page], title="Long Paper"))

    body = client.post("/api/v1/rag/ask", json={"question": f"module {words[20]} stage", "top_k": 1}).json()

    assert len(body["citations"]) == 1
    prompt = env["llm"][-1]["json"]["messages"][-1]["content"]
    assert prompt.count("[Page 1 | chunk") >= 2  # the hit plus at least one neighbour


def test_ask_can_filter_by_paper(env):
    client = env["client"]
    first = upload(client, make_pdf([ATTENTION_TEXT], title="Attention Study")).json()["paper"]["id"]
    second = upload(client, make_pdf([CNN_TEXT], title="Vision Study")).json()["paper"]["id"]

    body = client.post(
        "/api/v1/rag/ask",
        json={"question": "self-attention transformers convolutional networks", "paper_ids": [second]},
    ).json()

    assert body["citations"] and {c["paper_id"] for c in body["citations"]} == {second}
    assert first != second


def test_ask_fails_cleanly_without_api_key(env):
    client = env["client"]
    upload(client, make_pdf([ATTENTION_TEXT], title="Attention Study"))
    env["settings"].OPENROUTER_API_KEY = ""

    response = client.post("/api/v1/rag/ask", json={"question": "How does self-attention work?"})
    assert response.status_code == 503


def test_ask_validates_input(env):
    assert env["client"].post("/api/v1/rag/ask", json={"question": "x"}).status_code == 422


# ----------------------------------------------------------------------- deletion
def test_delete_removes_paper_vectors_and_file(env):
    client, service = env["client"], env["service"]
    paper = upload(client, make_pdf([ATTENTION_TEXT], title="Attention Study")).json()["paper"]
    stored = list(Path(env["settings"].UPLOAD_DIR).glob("*.pdf"))
    assert stored and service.index_size > 0

    assert client.delete(f"/api/v1/papers/{paper['id']}").status_code == 204

    assert client.get(f"/api/v1/papers/{paper['id']}").status_code == 404
    assert client.delete(f"/api/v1/papers/{paper['id']}").status_code == 404
    assert service.index_size == 0
    assert not any(p.exists() for p in stored)
    body = client.post("/api/v1/rag/ask", json={"question": "How does self-attention work?"}).json()
    assert body["citations"] == []
