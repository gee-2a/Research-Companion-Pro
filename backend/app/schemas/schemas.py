"""Pydantic v2 request/response schemas."""
from __future__ import annotations

from datetime import datetime

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PaperOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    filename: str
    file_hash: str
    total_pages: int
    chunk_count: int = 0
    created_at: datetime


class UploadResponse(BaseModel):
    message: str = "Paper uploaded and indexed."
    paper: PaperOut
    chunks_indexed: int


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=6000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20, description="Defaults to the TOP_K setting.")
    paper_ids: list[int] | None = Field(
        default=None, description="Optionally restrict retrieval to these papers."
    )
    history: list[ChatTurn] = Field(
        default_factory=list, max_length=20, description="Earlier turns of this chat, oldest first."
    )


class Citation(BaseModel):
    paper_id: int
    paper_title: str
    page_number: int
    chunk_id: int
    score: float
    snippet: str
    kind: Literal["match", "overview"] = "match"


class AskResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    model: str | None = None
