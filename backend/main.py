"""Research Companion Pro - FastAPI application entrypoint."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.db.session import SessionLocal, init_db
from app.services.api_routes import router
from app.services.rag_service import RAGError, get_rag_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)  # storage/uploads
    settings.FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)  # storage/faiss_indexes
    init_db()
    rag = get_rag_service()
    with SessionLocal() as db:
        rag.ensure_index_consistent(db)
    rag.warmup()  # load the embedding model once, before the first request
    yield


app = FastAPI(title="Research Companion Pro", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)


@app.exception_handler(RAGError)
async def rag_error_handler(_: Request, exc: RAGError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logging.getLogger("uvicorn.error").exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal error ({type(exc).__name__}): {str(exc)[:400]}"},
    )


@app.get("/health", tags=["system"])
def health() -> dict:
    return {
        "status": "ok",
        "indexed_vectors": get_rag_service().index_size,
        "assistant_name": settings.ASSISTANT_NAME,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
