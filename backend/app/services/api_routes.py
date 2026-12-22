"""FastAPI endpoints. All logic lives in rag_service.py; errors are mapped in main.py."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.schemas.schemas import AskRequest, AskResponse, PaperOut, UploadResponse
from app.services.rag_service import RAGService, get_rag_service

router = APIRouter(prefix="/api/v1")


@router.post(
    "/papers/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["papers"],
)
def upload_paper(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    rag: RAGService = Depends(get_rag_service),
) -> UploadResponse:
    data = file.file.read(rag.settings.max_file_bytes + 1)
    paper, chunk_count = rag.ingest_pdf(db, file.filename or "upload.pdf", data)
    return UploadResponse(paper=PaperOut.model_validate(paper), chunks_indexed=chunk_count)


@router.get("/papers", response_model=list[PaperOut], tags=["papers"])
def list_papers(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    rag: RAGService = Depends(get_rag_service),
) -> list[PaperOut]:
    return [PaperOut.model_validate(p) for p in rag.list_papers(db, limit, offset)]


@router.get("/papers/{paper_id}", response_model=PaperOut, tags=["papers"])
def get_paper(
    paper_id: int,
    db: Session = Depends(get_db),
    rag: RAGService = Depends(get_rag_service),
) -> PaperOut:
    return PaperOut.model_validate(rag.get_paper(db, paper_id))


@router.delete("/papers/{paper_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["papers"])
def delete_paper(
    paper_id: int,
    db: Session = Depends(get_db),
    rag: RAGService = Depends(get_rag_service),
) -> Response:
    rag.delete_paper(db, paper_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/rag/ask", response_model=AskResponse, tags=["rag"])
async def ask(
    body: AskRequest,
    db: Session = Depends(get_db),
    rag: RAGService = Depends(get_rag_service),
) -> AskResponse:
    return await rag.ask(db, body.question, body.top_k, body.paper_ids, body.history)
