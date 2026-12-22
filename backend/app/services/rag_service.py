"""All-in-one RAG engine: PDF ingestion, chunking, embeddings, FAISS, retrieval and LLM answers."""
from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

# macOS: torch and faiss each bundle their own libomp. Without these two guards the
# uvicorn worker segfaults mid-request (Swagger shows "Failed to fetch"):
#   1. OMP_NUM_THREADS=1 must be set before either library loads; otherwise a faiss
#      search on a threadpool thread (FastAPI sync endpoints / run_in_threadpool) crashes
#      the next torch encode, or vice versa. omp_set_num_threads() is per-thread, so it
#      cannot do this job.
#   2. torch must be imported before faiss, or the first encode() segfaults.
os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch  # noqa: E402,F401,I001  (import order matters, see above)
import faiss  # noqa: I001
import httpx
import numpy as np
from sqlalchemy import and_, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.models.models import Paper, PaperChunk
from app.schemas.schemas import AskResponse, ChatTurn, Citation

try:  # PyMuPDF >= 1.24.3 exposes `pymupdf`; older releases only expose `fitz`
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_TEMPLATE = (
    "You are {name}, an academic research assistant with a warm, curious, encouraging personality, "
    "like a brilliant labmate who loves explaining papers.\n\n"
    "How you work:\n"
    "- Answer questions using the provided research evidence. Cite important factual claims with the "
    "paper title and page number, for example (Paper Title, p. 4). Never invent citations.\n"
    "- The evidence is a set of excerpts retrieved from the user's papers and may be partial. Synthesize "
    "across excerpts. Explain in plain language first, then add the technical detail. Use short "
    "paragraphs, bullets for lists, and a quick analogy or tiny example when an idea is hard.\n"
    "- If the excerpts only partly answer the question, share what they do support, say clearly what is "
    "missing, and suggest a sharper question or which part of the paper to check. Never pad with "
    "unsupported claims. General background knowledge is allowed only when you label it as general "
    "knowledge and do not cite it.\n"
    "- Be conversational: greet back, use earlier messages in this chat to understand follow-ups, and "
    "when it helps end with one short, relevant follow-up question or suggestion (not every time).\n"
    "- If the user asks about something unrelated to the papers, answer briefly and kindly, then "
    "offer to go back to their research.\n"
    "- Keep a friendly, lightly enthusiastic tone. Use at most one emoji, and only occasionally."
)


def build_system_prompt(name: str) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(name=name)


REWRITE_PROMPT = (
    "You rewrite chat messages into standalone search queries for a research-paper search engine. "
    "Using the conversation, rewrite the user's latest message so that it makes sense on its own "
    "(resolve references like 'it', 'that method', 'the second paper'). Keep key technical terms. "
    "Output only the rewritten query, with no quotes and no explanation."
)

_STOPWORDS = frozenset(
    "the and for are but not you your with this that these those from have has had was were will would "
    "can could should what which who whom whose when where why how does did doing done into onto about "
    "than then them they their there here also any all some such more most other its our out over under "
    "paper papers study article work tell explain please give show".split()
)
_BROAD_RE = re.compile(
    r"\b(summar\w*|overview|abstract|tl;?dr|big picture|main (idea|point|contribution|finding)s?|"
    r"key (finding|contribution|takeaway|idea|result)s?|what is (this|the) (paper|study|work|article)|"
    r"(paper|study|article|work) (is )?about|explain (this|the) (paper|study|work)|conclusions?|"
    r"introduction|objectives?|research question|limitations?|future work)\b",
    re.I,
)


# --------------------------------------------------------------------------- errors
class RAGError(Exception):
    """Base error; ``status_code`` is used by the API's exception handler."""

    status_code = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidPDFError(RAGError):
    status_code = 400


class FileTooLargeError(RAGError):
    status_code = 413


class EmptyPDFError(RAGError):
    status_code = 422


class DuplicatePaperError(RAGError):
    status_code = 409


class PaperNotFoundError(RAGError):
    status_code = 404


class LLMNotConfiguredError(RAGError):
    status_code = 503


class LLMError(RAGError):
    status_code = 502


# --------------------------------------------------------------------------- chunking
_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ": ", ", ", " "]


def _split_keep(text: str, sep: str) -> list[str]:
    parts = text.split(sep)
    pieces = [p + sep for p in parts[:-1]] + [parts[-1]]
    return [p for p in pieces if p]


def _atomize(text: str, size: int, seps: list[str]) -> list[str]:
    """Recursively break text into pieces no longer than ``size``, preferring coarse separators."""
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i : i + size] for i in range(0, len(text), size)]
    out: list[str] = []
    for part in _split_keep(text, seps[0]):
        out.extend(_atomize(part, size, seps[1:]) if len(part) > size else [part])
    return out


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Recursive splitter: chunks <= chunk_size, sentence-aligned, with whole-piece overlap."""
    text = text.strip()
    if not text:
        return []
    pieces = _atomize(text, chunk_size, _SEPARATORS)

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for piece in pieces:
        if current and current_len + len(piece) > chunk_size:
            chunks.append("".join(current).strip())
            carry: list[str] = []
            carry_len = 0
            for prev in reversed(current):
                if carry_len + len(prev) > overlap:
                    break
                carry.insert(0, prev)
                carry_len += len(prev)
            if carry_len + len(piece) > chunk_size:
                carry, carry_len = [], 0
            current, current_len = carry, carry_len
        current.append(piece)
        current_len += len(piece)
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def _clean_block(text: str) -> str:
    text = text.replace("\x00", "")  # PostgreSQL rejects NUL characters
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)  # re-join words hyphenated at line ends
    text = re.sub(r"\s+", " ", text)
    return text.strip()


@dataclass
class ChunkRecord:
    page_number: int
    text: str


@dataclass
class RetrievedChunk:
    chunk: PaperChunk
    score: float  # cosine similarity (0 for overview chunks)
    final: float = 0.0  # rank score: similarity + keyword bonus
    kind: str = "match"  # "match" or "overview"


# --------------------------------------------------------------------------- embeddings
@lru_cache(maxsize=2)
def get_embedding_model(name: str):
    """Load and cache the SentenceTransformer on CPU (works on Apple Silicon and Intel)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name, device="cpu")


# --------------------------------------------------------------------------- service
class RAGService:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Any | None = None,
        client_factory: Callable[[], httpx.AsyncClient] | None = None,
    ):
        self.settings = settings or get_settings()
        self._embedder = embedder
        self._client_factory = client_factory or (
            lambda: httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))
        )
        self._lock = threading.RLock()
        self._index: faiss.Index | None = None
        if hasattr(faiss, "omp_set_num_threads"):
            faiss.omp_set_num_threads(1)  # avoids OpenMP clashes with torch on macOS
        self._load_index()

    # ----- embeddings
    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = get_embedding_model(self.settings.EMBEDDING_MODEL)
        return self._embedder

    def warmup(self) -> None:
        self.embedder  # noqa: B018  (forces the model to load)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss.normalize_L2(vectors)  # inner product == cosine similarity
        return vectors

    # ----- FAISS index management
    @property
    def index_size(self) -> int:
        with self._lock:
            return int(self._index.ntotal) if self._index is not None else 0

    def _load_index(self) -> None:
        path = Path(self.settings.FAISS_INDEX_PATH)
        if path.exists():
            try:
                self._index = faiss.read_index(str(path))
                logger.info("Loaded FAISS index with %d vectors", self._index.ntotal)
            except Exception:  # corrupted file: rebuilt by ensure_index_consistent()
                logger.exception("Could not read FAISS index at %s; starting empty", path)
                self._index = None

    def _new_index(self) -> faiss.Index:
        dim = int(self.embedder.get_sentence_embedding_dimension())
        return faiss.IndexIDMap2(faiss.IndexFlatIP(dim))

    def _save_index(self) -> None:
        with self._lock:
            if self._index is None:
                return
            path = Path(self.settings.FAISS_INDEX_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            faiss.write_index(self._index, str(tmp))
            os.replace(tmp, path)

    def _remove_vectors(self, ids: list[int]) -> None:
        with self._lock:
            if self._index is not None and ids:
                self._index.remove_ids(np.array(ids, dtype=np.int64))

    def ensure_index_consistent(self, db: Session) -> bool:
        """Rebuild the FAISS index from PostgreSQL if the vector count and chunk count differ."""
        chunk_count = int(db.scalar(select(func.count(PaperChunk.id))) or 0)
        if chunk_count == self.index_size:
            return False
        logger.warning("FAISS index (%d) out of sync with DB (%d chunks); rebuilding", self.index_size, chunk_count)
        with self._lock:
            if chunk_count == 0:
                self._index = None
                Path(self.settings.FAISS_INDEX_PATH).unlink(missing_ok=True)
                return True
            rows = db.execute(
                select(PaperChunk.id, PaperChunk.content).order_by(PaperChunk.id)
            ).all()
            index = self._new_index()
            for start in range(0, len(rows), 256):
                batch = rows[start : start + 256]
                index.add_with_ids(
                    self.embed([r.content for r in batch]),
                    np.array([r.id for r in batch], dtype=np.int64),
                )
            self._index = index
            self._save_index()
        return True

    # ----- PDF handling
    def _validate(self, filename: str, data: bytes) -> None:
        if not filename.lower().endswith(".pdf"):
            raise InvalidPDFError("Only .pdf files are accepted.")
        if not data:
            raise InvalidPDFError("The uploaded file is empty.")
        if len(data) > self.settings.max_file_bytes:
            raise FileTooLargeError(f"File exceeds the {self.settings.MAX_FILE_SIZE_MB} MB limit.")
        if b"%PDF-" not in data[:1024]:
            raise InvalidPDFError("The file is not a valid PDF.")

    def _extract(self, data: bytes, filename: str) -> tuple[str, int, list[tuple[int, str]]]:
        """Return (title, total_pages, [(page_number, text), ...]) using PyMuPDF."""
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise InvalidPDFError("The file could not be opened as a PDF.") from exc
        try:
            if doc.needs_pass:
                raise InvalidPDFError("Password-protected PDFs are not supported.")
            if doc.page_count == 0:
                raise InvalidPDFError("The PDF has no pages.")
            pages: list[tuple[int, str]] = []
            for number, page in enumerate(doc, start=1):
                blocks = page.get_text("blocks", sort=True)
                texts = [_clean_block(b[4]) for b in blocks if b[6] == 0]
                pages.append((number, "\n\n".join(t for t in texts if t)))
            total_pages = doc.page_count
            meta_title = ((doc.metadata or {}).get("title") or "").strip()
        except RAGError:
            raise
        except Exception as exc:
            raise InvalidPDFError("The PDF could not be read.") from exc
        finally:
            doc.close()

        title = self._pick_title(meta_title, pages, filename)
        return title, total_pages, pages

    @staticmethod
    def _pick_title(meta_title: str, pages: list[tuple[int, str]], filename: str) -> str:
        meta_title = _clean_block(meta_title)
        if len(meta_title) >= 4 and not re.search(r"\.(pdf|docx?|tex)$|^microsoft word", meta_title, re.I):
            return meta_title[:500]
        first_text = next((t for _, t in pages if t), "")
        first_block = first_text.split("\n\n", 1)[0].strip()
        if len(first_block) >= 4:
            return first_block[:200]
        return Path(filename).stem[:200] or "Untitled"

    def _chunk_pages(self, pages: list[tuple[int, str]]) -> list[ChunkRecord]:
        records: list[ChunkRecord] = []
        for page_number, text in pages:
            for piece in split_text(text, self.settings.CHUNK_SIZE, self.settings.CHUNK_OVERLAP):
                records.append(ChunkRecord(page_number=page_number, text=piece))
        return records

    def _store_file(self, file_hash: str, filename: str, data: bytes) -> Path:
        upload_dir = Path(self.settings.UPLOAD_DIR)
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name)[:100] or "paper.pdf"
        path = upload_dir / f"{file_hash[:16]}_{safe}"
        path.write_bytes(data)
        return path

    # ----- ingestion
    def ingest_pdf(self, db: Session, filename: str, data: bytes) -> tuple[Paper, int]:
        """Validate -> extract -> hash/dedupe -> chunk -> embed -> FAISS -> PostgreSQL -> save index."""
        self._validate(filename, data)

        file_hash = hashlib.sha256(data).hexdigest()
        existing = db.scalar(select(Paper).where(Paper.file_hash == file_hash))
        if existing is not None:
            raise DuplicatePaperError(f"This PDF was already uploaded (paper id {existing.id}).")

        title, total_pages, pages = self._extract(data, filename)
        records = self._chunk_pages(pages)
        if not records:
            raise EmptyPDFError("No extractable text found (the PDF may be a scanned image).")

        vectors = self.embed([r.text for r in records])
        file_path = self._store_file(file_hash, filename, data)

        added_ids: list[int] = []
        try:
            paper = Paper(
                title=title,
                filename=Path(filename).name[:255],
                file_path=str(file_path),
                file_hash=file_hash,
                total_pages=total_pages,
            )
            db.add(paper)
            db.flush()
            rows = [
                PaperChunk(
                    paper_id=paper.id,
                    chunk_index=i,
                    content=r.text,
                    page_number=r.page_number,
                )
                for i, r in enumerate(records)
            ]
            db.add_all(rows)
            db.flush()
            for row in rows:
                row.faiss_vector_id = row.id
            db.flush()

            ids = np.array([row.id for row in rows], dtype=np.int64)
            with self._lock:
                if self._index is None:
                    self._index = self._new_index()
                self._index.add_with_ids(vectors, ids)
            added_ids = [int(i) for i in ids]

            db.commit()
        except IntegrityError as exc:
            db.rollback()
            self._remove_vectors(added_ids)
            file_path.unlink(missing_ok=True)
            raise DuplicatePaperError("This PDF was already uploaded.") from exc
        except Exception:
            db.rollback()
            self._remove_vectors(added_ids)
            file_path.unlink(missing_ok=True)
            raise

        self._save_index()
        db.refresh(paper)
        return paper, len(records)

    # ----- paper management
    def list_papers(self, db: Session, limit: int = 100, offset: int = 0) -> list[Paper]:
        stmt = select(Paper).order_by(Paper.created_at.desc(), Paper.id.desc()).limit(limit).offset(offset)
        return list(db.scalars(stmt))

    def get_paper(self, db: Session, paper_id: int) -> Paper:
        paper = db.get(Paper, paper_id)
        if paper is None:
            raise PaperNotFoundError(f"Paper {paper_id} not found.")
        return paper

    def delete_paper(self, db: Session, paper_id: int) -> None:
        paper = self.get_paper(db, paper_id)
        vector_ids = [
            int(v)
            for v in db.scalars(
                select(PaperChunk.faiss_vector_id).where(
                    PaperChunk.paper_id == paper_id, PaperChunk.faiss_vector_id.is_not(None)
                )
            )
        ]
        file_path = paper.file_path
        db.delete(paper)
        db.commit()
        self._remove_vectors(vector_ids)
        self._save_index()
        Path(file_path).unlink(missing_ok=True)

    # ----- retrieval
    @staticmethod
    def _keywords(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]{2,}", text.lower()) if w not in _STOPWORDS}

    def retrieve(
        self,
        db: Session,
        query: str,
        top_k: int | None = None,
        paper_ids: list[int] | None = None,
    ) -> list[RetrievedChunk]:
        """Vector search over-fetches candidates, then re-ranks them with a keyword-overlap bonus."""
        k = top_k or self.settings.TOP_K
        if self.index_size == 0:
            return []

        query_vector = self.embed([query])
        with self._lock:
            index = self._index
            if index is None or index.ntotal == 0:
                return []
            fetch_k = min(int(index.ntotal), max(k * 4, 24) * (3 if paper_ids else 1))
            scores, ids = index.search(query_vector, fetch_k)

        similarity = {int(i): float(s) for i, s in zip(ids[0], scores[0]) if i != -1}
        if not similarity:
            return []

        stmt = (
            select(PaperChunk)
            .options(joinedload(PaperChunk.paper))
            .where(PaperChunk.faiss_vector_id.in_(list(similarity)))
        )
        terms = self._keywords(query)
        hits: list[RetrievedChunk] = []
        for chunk in db.scalars(stmt).unique():
            if paper_ids and chunk.paper_id not in paper_ids:
                continue
            cosine = similarity[chunk.faiss_vector_id]
            overlap = len(terms & self._keywords(chunk.content)) / len(terms) if terms else 0.0
            if cosine < self.settings.SIMILARITY_THRESHOLD and overlap < 0.5:
                continue
            hits.append(RetrievedChunk(chunk=chunk, score=cosine, final=0.75 * cosine + 0.25 * overlap))
        hits.sort(key=lambda h: h.final, reverse=True)
        return hits[:k]

    def _overview_scope(self, db: Session, hits: list[RetrievedChunk], paper_ids: list[int] | None) -> list[int]:
        if paper_ids:
            return list(paper_ids)[:4]
        seen: list[int] = []
        for hit in hits:
            if hit.chunk.paper_id not in seen:
                seen.append(hit.chunk.paper_id)
        if seen:
            return seen[:3]
        return list(db.scalars(select(Paper.id).order_by(Paper.created_at.desc(), Paper.id.desc()).limit(3)))

    def _overview(self, db: Session, scope: list[int]) -> list[RetrievedChunk]:
        """Opening and closing chunks of each paper: abstract, introduction and conclusions."""
        extras: list[RetrievedChunk] = []
        for paper_id in scope:
            last = db.scalar(select(func.max(PaperChunk.chunk_index)).where(PaperChunk.paper_id == paper_id))
            if last is None:
                continue
            wanted = sorted({i for i in (0, 1, 2, last - 1, last) if 0 <= i <= last})
            stmt = (
                select(PaperChunk)
                .options(joinedload(PaperChunk.paper))
                .where(PaperChunk.paper_id == paper_id, PaperChunk.chunk_index.in_(wanted))
            )
            extras.extend(
                RetrievedChunk(chunk=c, score=0.0, final=0.0, kind="overview") for c in db.scalars(stmt).unique()
            )
        return extras

    def _neighbors(self, db: Session, chunks: list[PaperChunk]) -> list[PaperChunk]:
        """The chunks directly before and after each retrieved chunk, for surrounding context."""
        have = {(c.paper_id, c.chunk_index) for c in chunks}
        wanted = {
            (c.paper_id, c.chunk_index + d) for c in chunks for d in (-1, 1) if c.chunk_index + d >= 0
        } - have
        if not wanted:
            return []
        clauses = [and_(PaperChunk.paper_id == p, PaperChunk.chunk_index == i) for p, i in wanted]
        stmt = select(PaperChunk).options(joinedload(PaperChunk.paper)).where(or_(*clauses))
        return list(db.scalars(stmt).unique())

    def build_context(self, primary: list[RetrievedChunk], neighbors: list[PaperChunk] | None = None) -> str:
        """Group chunks by paper (best-ranked first), keep reading order, respect the context budget."""
        budget = self.settings.MAX_CONTEXT_CHARS
        selected: dict[int, PaperChunk] = {}
        used = 0
        for chunk in [r.chunk for r in primary] + list(neighbors or []):
            if chunk.id in selected:
                continue
            if selected and used + len(chunk.content) > budget:
                continue
            selected[chunk.id] = chunk
            used += len(chunk.content)

        paper_order: list[int] = []
        for chunk in selected.values():
            if chunk.paper_id not in paper_order:
                paper_order.append(chunk.paper_id)

        blocks: list[str] = []
        for paper_id in paper_order:
            items = sorted((c for c in selected.values() if c.paper_id == paper_id), key=lambda c: c.chunk_index)
            lines = [f'=== Paper: "{items[0].paper.title}" ===']
            previous: int | None = None
            for c in items:
                if previous is not None and c.chunk_index != previous + 1:
                    lines.append("[...]")
                lines.append(f"[Page {c.page_number} | chunk {c.id}]\n{c.content}")
                previous = c.chunk_index
            blocks.append("\n\n".join(lines))
        return "\n\n".join(blocks)

    def gather(
        self,
        db: Session,
        query: str,
        top_k: int | None,
        paper_ids: list[int] | None,
        broad: bool,
    ) -> tuple[list[RetrievedChunk], str]:
        hits = self.retrieve(db, query, top_k, paper_ids)
        primary = list(hits)
        if broad:
            known = {h.chunk.id for h in hits}
            primary += [e for e in self._overview(db, self._overview_scope(db, hits, paper_ids)) if e.chunk.id not in known]
        if not primary:
            return [], ""
        neighbors = self._neighbors(db, [r.chunk for r in primary])
        return primary, self.build_context(primary, neighbors)

    def _library_titles(self, db: Session, paper_ids: list[int] | None) -> list[str]:
        stmt = select(Paper.title).order_by(Paper.created_at.desc(), Paper.id.desc()).limit(25)
        if paper_ids:
            stmt = stmt.where(Paper.id.in_(paper_ids))
        return list(db.scalars(stmt))

    # ----- generation
    async def _chat(self, messages: list[dict], temperature: float = 0.5, max_tokens: int = 1200) -> str:
        if not self.settings.OPENROUTER_API_KEY:
            raise LLMNotConfiguredError("OPENROUTER_API_KEY is not configured in backend/.env.")

        payload = {
            "model": self.settings.OPENROUTER_MODEL,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.settings.OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
            "X-Title": "Research Companion Pro",
        }
        url = f"{self.settings.OPENROUTER_BASE_URL.rstrip('/')}/chat/completions"
        try:
            async with self._client_factory() as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            raise LLMError(f"OpenRouter request failed: {exc}") from exc

        if response.status_code != 200:
            raise LLMError(f"OpenRouter returned HTTP {response.status_code}: {response.text[:300]}")
        try:
            return str(response.json()["choices"][0]["message"]["content"]).strip()
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("OpenRouter returned an unexpected response format.") from exc

    def _trim_history(self, history: list[ChatTurn] | None) -> list[ChatTurn]:
        turns = list(history or [])[-self.settings.HISTORY_TURNS :]
        return [ChatTurn(role=t.role, content=t.content[:1500]) for t in turns if t.content.strip()]

    async def _condense_question(self, question: str, history: list[ChatTurn]) -> str:
        """Turn a follow-up ('what about its limits?') into a standalone search query."""
        convo = "\n".join(f"{t.role}: {t.content[:500]}" for t in history[-6:])
        messages = [
            {"role": "system", "content": REWRITE_PROMPT},
            {
                "role": "user",
                "content": f"Conversation:\n{convo}\n\nLatest message: {question}\n\nStandalone query:",
            },
        ]
        try:
            rewritten = (await self._chat(messages, temperature=0.0, max_tokens=80)).strip().strip('"')
        except RAGError:
            return question
        return rewritten[:500] or question

    def _build_user_message(self, question: str, context: str, titles: list[str]) -> str:
        library = "; ".join(f'"{t}"' for t in titles) if titles else "none uploaded yet"
        evidence = context or "(no relevant excerpts were found for this message)"
        return (
            f"Papers in the library: {library}\n\n"
            f"Excerpts retrieved from the papers for this message:\n{evidence}\n\n"
            f"User message: {question}\n\n"
            f"Reply as {self.settings.ASSISTANT_NAME}. Ground research claims in the excerpts and cite them "
            "as (Paper Title, p. N). If there are no relevant excerpts, respond naturally: greet, chat, or "
            "explain what you could not find and suggest how to rephrase. Never invent paper content."
        )

    async def ask(
        self,
        db: Session,
        question: str,
        top_k: int | None = None,
        paper_ids: list[int] | None = None,
        history: list[ChatTurn] | None = None,
    ) -> AskResponse:
        turns = self._trim_history(history)
        query = await self._condense_question(question, turns) if turns else question
        broad = bool(_BROAD_RE.search(question) or _BROAD_RE.search(query))

        primary, context = await run_in_threadpool(self.gather, db, query, top_k, paper_ids, broad)
        titles = await run_in_threadpool(self._library_titles, db, paper_ids)

        messages = [{"role": "system", "content": build_system_prompt(self.settings.ASSISTANT_NAME)}]
        messages += [{"role": t.role, "content": t.content} for t in turns]
        messages.append({"role": "user", "content": self._build_user_message(question, context, titles)})
        answer = await self._chat(messages)

        citations = [
            Citation(
                paper_id=h.chunk.paper_id,
                paper_title=h.chunk.paper.title,
                page_number=h.chunk.page_number,
                chunk_id=h.chunk.id,
                score=round(h.score, 4),
                snippet=h.chunk.content[:300],
                kind=h.kind,
            )
            for h in primary
        ]
        return AskResponse(
            question=question,
            answer=answer,
            citations=citations,
            model=self.settings.OPENROUTER_MODEL,
        )


@lru_cache
def get_rag_service() -> RAGService:
    """Process-wide singleton, also used as a FastAPI dependency."""
    return RAGService(get_settings())
