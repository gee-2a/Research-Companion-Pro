# Research Companion Pro

Research Companion Pro is a web app for chatting with research papers. Upload PDFs, ask questions across your library or selected papers, and review cited source passages in the answers.

## Features

- PDF upload, text extraction, and semantic indexing
- Conversational question answering with paper selection and source citations
- Paper library with delete support
- FastAPI backend and React/Vite frontend, connected through an Express API proxy

## Requirements

- Python 3.10 or newer
- Node.js and npm
- PostgreSQL, or another SQLAlchemy database configured with `DATABASE_URL`
- An [OpenRouter](https://openrouter.ai/) API key for question answering

## Run locally

### 1. Configure the backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `backend/.env` and set `DATABASE_URL` to your database and `OPENROUTER_API_KEY` to your key. The default database URL expects a local PostgreSQL database named `research_companion`.

Start the API from the `backend` directory:

```bash
uvicorn main:app --reload --port 8000
```

On startup, the backend initializes its database tables and loads the configured sentence-transformer embedding model. Uploaded PDFs and the FAISS index are stored under `backend/storage/` by default; this generated data is excluded from Git.

### 2. Start the frontend

In a second terminal, from the repository root:

```bash
cd frontend
npm ci
npm run dev
```

Open the Vite URL shown in the terminal (usually `http://localhost:5173`). The development Express proxy forwards API requests to `http://127.0.0.1:8000`.

For a production-style frontend, run `npm run build` and then `npm start` from `frontend`. The Express server listens on port `3001` by default. Set `BACKEND_URL` if the API is hosted elsewhere, or `PORT` to change the Express port.

## API

The interactive API documentation is available at `http://127.0.0.1:8000/docs` while the backend is running. Main endpoints use the `/api/v1` prefix:

- `POST /papers/upload` — upload and index a PDF
- `GET /papers` — list indexed papers
- `GET /papers/{paper_id}` — get a paper
- `DELETE /papers/{paper_id}` — remove a paper
- `POST /rag/ask` — ask a question and receive an answer with citations

The `/health` endpoint reports backend status and the number of indexed vectors.

## Configuration

Backend settings and defaults are defined in `backend/app/core/config.py`. Put local overrides in `backend/.env`; do not commit that file. `backend/.env.example` lists the common settings.

## Tests

From the `backend` directory with its virtual environment active:

```bash
pytest
```
