"""SQLAlchemy 2.0 models: Paper and PaperChunk."""
from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Index, Integer, String, Text, func, select
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    column_property,
    mapped_column,
    relationship,
)


class Base(DeclarativeBase):
    pass


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    # SHA-256 hex digest of the PDF bytes; the unique index blocks duplicate uploads.
    file_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    total_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    chunks: Mapped[list["PaperChunk"]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        order_by="PaperChunk.chunk_index",
    )


class PaperChunk(Base):
    __tablename__ = "paper_chunks"
    __table_args__ = (Index("ix_paper_chunks_paper_id_chunk_index", "paper_id", "chunk_index"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    # ID of this chunk's vector inside the FAISS index (equal to the chunk's primary key).
    faiss_vector_id: Mapped[int | None] = mapped_column(Integer, unique=True, index=True, nullable=True)

    paper: Mapped["Paper"] = relationship(back_populates="chunks")


# Read-only computed column: number of chunks per paper.
Paper.chunk_count = column_property(
    select(func.count(PaperChunk.id))
    .where(PaperChunk.paper_id == Paper.id)
    .correlate_except(PaperChunk)
    .scalar_subquery()
)
