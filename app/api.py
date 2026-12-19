"""
api.py

FastAPI wrapper exposing the RAG assistant as an HTTP endpoint that your
PHP backend (SolveSchools) can call over the network.

Run it with:
    uvicorn api:app --host 0.0.0.0 --port 8000

Your PHP side then calls it like any other HTTP API, e.g. with cURL:

    $ch = curl_init("http://<this-service-host>:8000/ask");
    curl_setopt($ch, CURLOPT_POST, true);
    curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
    curl_setopt($ch, CURLOPT_HTTPHEADER, ["Content-Type: application/json"]);
    curl_setopt($ch, CURLOPT_POSTFIELDS, json_encode([
        "question"   => "which setting should I do first?",
        "session_id" => "user-123",   // stable per logged-in user/conversation
    ]));
    $response = json_decode(curl_exec($ch), true);
    echo $response["answer"];
"""

import logging
import os
import threading
from typing import Dict, List

from dotenv import load_dotenv
from fastapi.middleware.cors import CORSMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel, Field
import secrets
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from main import build_qa_chain, get_pipeline

from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi import Request
from starlette.concurrency import run_in_threadpool


load_dotenv()

logger = logging.getLogger(__name__)

app = FastAPI(title="SolveSchools AI Assistant")

@app.exception_handler(RequestValidationError)
async def log_validation_errors(request: Request, exc: RequestValidationError):
    logger.warning(
        "422 on %s %s | content-type=%r | content-length=%r | errors=%s",
        request.method, request.url.path,
        request.headers.get("content-type"),
        request.headers.get("content-length"),
        exc.errors(),
    )
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})

# Since the browser calls this API directly (not proxied through PHP),
# CORS must explicitly allow SolveSchools' own domain(s). Read from .env
# so this same committed code works locally and on the VPS without any
# code edits — only the .env file differs between environments (and .env
# is never committed to git).
#
# .env should contain something like:
#   ALLOWED_ORIGINS=http://localhost:8080,https://www.yourschoolsite.com
_raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost,http://localhost:8080,https://solveschools.com.ng,https://www.solveschools.com.ng",
)
ALLOWED_ORIGINS = [o.strip().rstrip("/") for o in _raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=r"^https://[a-zA-Z0-9-]+\.solveschools\.com\.ng$",
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
    allow_credentials=False,
)

# Built once at process startup, reused for every request — NOT rebuilt
# per-question. Rebuilding the whole pipeline per request would re-check
# every file's hash and be far too slow for an HTTP endpoint.
qa_chain = None

# Per-session conversation memory: {session_id: [HumanMessage, AIMessage, ...]}
# IMPORTANT: this is in-memory only. It resets if this process restarts,
# and won't be shared across multiple worker processes/machines. Fine for
# a single-instance deployment; see the note at the bottom of this file
# for what to do once you need to scale past one process.
_session_histories: Dict[str, List[BaseMessage]] = {}
_history_lock = threading.Lock()

MAX_HISTORY_MESSAGES = 20  # keep last N messages per session, bounds memory + token cost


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
    """PHP can poll this to confirm the service is up before sending real traffic."""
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
    """Call this when a user logs out / ends a chat, to free memory and start fresh next time."""
    with _history_lock:
        _session_histories.pop(session_id, None)
    return {"cleared": session_id}


# ---------------------------------------------------------------------------
# Admin endpoints (called server-to-server by the PHP admin panel)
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


@app.post("/admin/documents", dependencies=[Depends(require_admin)])
def admin_upload_document(file: UploadFile = File(...)) -> dict:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is too large (max 15 MB).")
    try:
        return get_pipeline().save_and_embed(file.filename or "", data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("Upload/embedding failed for %s", file.filename)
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


@app.put("/admin/documents/{filename}", dependencies=[Depends(require_admin)])
async def admin_upload_raw(filename: str, request: Request) -> dict:
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is too large (max 15 MB).")

    data = await request.body()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is too large (max 15 MB).")

    try:
        return await run_in_threadpool(get_pipeline().save_and_embed, filename, data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception:
        logger.exception("Upload/embedding failed for %s", filename)
        raise HTTPException(status_code=500, detail="Embedding failed. Check the server logs.")