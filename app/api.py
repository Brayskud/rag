"""
api.py

FastAPI wrapper exposing the RAG assistant as an HTTP endpoint, plus admin
endpoints (used server-to-server by the PHP admin panel) to list, upload+embed
and delete the documents the assistant uses.

Run it with (from the app/ folder):
    uvicorn api:app --host 127.0.0.1 --port 8000
"""

import logging
import os
import secrets
import threading
from typing import Dict, List

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from main import build_qa_chain, get_pipeline

# override=True: values in .env win over stale system environment variables.
load_dotenv(override=True)

logger = logging.getLogger(__name__)

app = FastAPI(title="SolveSchools AI Assistant")

# CORS: the browser calls /ask directly, so SolveSchools' own domains must be allowed.
# Set ALLOWED_ORIGINS in .env, e.g.
#   ALLOWED_ORIGINS=https://solveschools.com.ng,https://www.solveschools.com.ng
_raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost,http://localhost:8080,https://solveschools.com.ng,https://www.solveschools.com.ng",
)
ALLOWED_ORIGINS = [o.strip().rstrip("/") for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^https://[a-zA-Z0-9-]+\.solveschools\.com\.ng$",
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
    allow_credentials=False,
)

# Built once at startup, reused for every request.
qa_chain = None

# Per-session conversation memory (in-memory; resets on restart).
_session_histories: Dict[str, List[BaseMessage]] = {}
_history_lock = threading.Lock()

MAX_HISTORY_MESSAGES = 20


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question")
    session_id: str = Field(..., min_length=1, description="Stable ID per user/conversation")


class AskResponse(BaseModel):
    answer: str
    session_id: str


@app.on_event("startup")
def _startup() -> None:
    global qa_chain
    logger.info("Building QA chain at startup...")
    qa_chain = build_qa_chain()
    logger.info("QA chain ready. API is live.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "ready": qa_chain is not None}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    if qa_chain is None:
        raise HTTPException(status_code=503, detail="Assistant is still starting up. Try again shortly.")

    with _history_lock:
        history_snapshot = list(_session_histories.get(payload.session_id, []))

    try:
        result = qa_chain.invoke({"input": payload.question, "chat_history": history_snapshot})
    except Exception:
        logger.exception("Error answering question for session %s", payload.session_id)
        raise HTTPException(status_code=500, detail="Something went wrong answering that question.")

    answer = result["answer"]

    with _history_lock:
        history = _session_histories.setdefault(payload.session_id, [])
        history.append(HumanMessage(content=payload.question))
        history.append(AIMessage(content=answer))
        if len(history) > MAX_HISTORY_MESSAGES:
            _session_histories[payload.session_id] = history[-MAX_HISTORY_MESSAGES:]

    return AskResponse(answer=answer, session_id=payload.session_id)


@app.delete("/sessions/{session_id}")
def clear_session(session_id: str) -> dict:
    with _history_lock:
        _session_histories.pop(session_id, None)
    return {"cleared": session_id}


# ---------------------------------------------------------------------------
# Admin endpoints (called server-to-server by the PHP admin panel)
# Protected by ADMIN_API_KEY in .env, sent as the X-Admin-Key header.
# ---------------------------------------------------------------------------
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB


def require_admin(x_admin_key: str = Header(default="")) -> None:
    if not ADMIN_API_KEY:
        raise HTTPException(status_code=503, detail="Admin API is not configured.")
    if not secrets.compare_digest(x_admin_key.encode(), ADMIN_API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Unauthorized.")


@app.get("/admin/documents", dependencies=[Depends(require_admin)])
def admin_list_documents() -> dict:
    return {"documents": get_pipeline().list_documents()}


# Upload: the file is sent as the raw request body (no multipart needed).
@app.api_route("/admin/documents/{filename}", methods=["PUT", "POST"], dependencies=[Depends(require_admin)])
async def admin_upload_document(filename: str, request: Request) -> dict:
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is too large (max 15 MB).")

    data = await request.body()
    logger.warning("Upload %s: content-length=%s received=%d",
               filename, request.headers.get("content-length"), len(data))
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is too large (max 15 MB).")

    try:
        return await run_in_threadpool(get_pipeline().save_and_embed, filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("Upload/embedding failed for %s", filename)
        raise HTTPException(status_code=500, detail="Embedding failed. Check the server logs.")


@app.delete("/admin/documents/{path:path}", dependencies=[Depends(require_admin)])
def admin_delete_document(path: str) -> dict:
    try:
        get_pipeline().delete_document(path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Document not found.")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"deleted": path}