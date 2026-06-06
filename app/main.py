import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import zipfile
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
import asyncio
import threading
from datetime import datetime
from typing import Any, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

import docx
import pandas as pd
import PyPDF2
import requests
from fastapi import FastAPI, HTTPException
from fastapi import File, UploadFile
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore

try:
    from langchain_ollama import ChatOllama, OllamaEmbeddings
except ImportError:
    ChatOllama = None  # type: ignore
    OllamaEmbeddings = None  # type: ignore


BASE_DIR = Path(__file__).resolve().parent.parent
if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")
DATA_DIR = BASE_DIR / "data"
INDEX_DIR = BASE_DIR / "faiss_index"
FRONTEND_DIR = BASE_DIR / "frontend"
RULES_FILE = BASE_DIR / "AI_RULES.md"
MANIFEST_FILE = INDEX_DIR / "manifest.json"
INDEX_VERSION = 1
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 120
EXTRACTION_WORKERS = max(2, min(8, (os.cpu_count() or 2)))
DEFAULT_SEARCH_K = 3
DEFAULT_WEB_LIMIT = 2
MAX_HISTORY_TURNS = 8

app = FastAPI()
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


class ChatTurn(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=DEFAULT_SEARCH_K, ge=1, le=10)
    history: List[ChatTurn] = Field(default_factory=list)
    summary: str = ""


class SummaryRequest(BaseModel):
    history: List[ChatTurn] = Field(default_factory=list)


class SummaryResponse(BaseModel):
    summary: str


class UploadResponse(BaseModel):
    status: str
    saved_files: List[str]
    indexed_documents: int
    steps: List[str]
    skipped_reindex: bool = False


_vectorstore: Optional[FAISS] = None
_llm = None
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "what",
    "when",
    "where",
    "who",
    "why",
    "with",
}
_ALLOWED_UPLOAD_EXTENSIONS = {".txt", ".pdf", ".docx", ".xlsx", ".epub"}
_AI_RULES_CACHE: Optional[str] = None
_INDEX_STATE_CACHE: Optional[dict] = None

_index_build_lock = threading.Lock()
_index_build_status = "idle"
_index_build_steps: List[str] = []
_index_build_source_files = 0
_index_build_indexed_documents = 0
_index_build_skipped_reindex = False
_index_build_error = ""
_index_build_started_at: Optional[str] = None
_index_build_finished_at: Optional[str] = None


class TextExtractor(HTMLParser):
    """Tiny HTML/XML text extractor for EPUB contents."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: List[str] = []

    def handle_data(self, data: str) -> None:
        if data and data.strip():
            self.parts.append(data)

    def get_text(self) -> str:
        return " ".join(self.parts)


def get_llm_provider() -> str:
    """Return the active LLM provider name."""
    return os.getenv("LLM_PROVIDER", "openai").strip().lower()


def get_openrouter_base_url() -> str:
    return os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")


def is_running_in_docker() -> bool:
    """Detect whether the current process is running inside a container."""
    if os.path.exists("/.dockerenv"):
        return True
    try:
        with open("/proc/1/cgroup", "rt", encoding="utf-8") as handle:
            content = handle.read()
        return any(marker in content for marker in ("docker", "kubepods", "containerd"))
    except OSError:
        return False


def get_ollama_base_url() -> str:
    raw_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()
    base_url = raw_url.rstrip("/")

    if is_running_in_docker():
        parsed = urlparse(base_url)
        if parsed.scheme in {"http", "https"} and parsed.hostname in {"127.0.0.1", "localhost"}:
            rewritten = base_url.replace(parsed.hostname, "host.docker.internal", 1)
            print(
                "[WARN] Detected Docker environment and Ollama is configured to use a local loopback address. "
                f"Rewriting {base_url} to {rewritten}. "
                "If Ollama is not running on the Docker host, set OLLAMA_BASE_URL explicitly."
            )
            return rewritten

    return base_url


def _get_index_build_state() -> dict:
    return {
        "build_status": _index_build_status,
        "build_steps": list(_index_build_steps),
        "build_source_files": _index_build_source_files,
        "build_indexed_documents": _index_build_indexed_documents,
        "build_skipped_reindex": _index_build_skipped_reindex,
        "build_error": _index_build_error,
        "build_started_at": _index_build_started_at,
        "build_finished_at": _index_build_finished_at,
    }


def _set_index_build_state(
    status: str,
    steps: Optional[List[str]] = None,
    source_files: Optional[int] = None,
    indexed_documents: Optional[int] = None,
    skipped_reindex: Optional[bool] = None,
    error: Optional[str] = None,
    started_at: Optional[str] = None,
    finished_at: Optional[str] = None,
) -> None:
    global _index_build_status, _index_build_steps, _index_build_source_files
    global _index_build_indexed_documents, _index_build_skipped_reindex
    global _index_build_error, _index_build_started_at, _index_build_finished_at

    _index_build_status = status
    if steps is not None:
        _index_build_steps = steps
    if source_files is not None:
        _index_build_source_files = source_files
    if indexed_documents is not None:
        _index_build_indexed_documents = indexed_documents
    if skipped_reindex is not None:
        _index_build_skipped_reindex = skipped_reindex
    if error is not None:
        _index_build_error = error
    if started_at is not None:
        _index_build_started_at = started_at
    if finished_at is not None:
        _index_build_finished_at = finished_at


def _record_index_build_status(status: str, steps: List[str], source_files: int, indexed_documents: int, skipped_reindex: bool) -> None:
    _set_index_build_state(
        status=status,
        steps=steps,
        source_files=source_files,
        indexed_documents=indexed_documents,
        skipped_reindex=skipped_reindex,
        error="",
        finished_at=datetime.utcnow().isoformat() + "Z",
    )


def _start_background_index_build(force: bool = False) -> dict:
    global _index_build_status
    if _index_build_status == "running":
        return {
            "status": "running",
            **_get_index_build_state(),
        }

    _set_index_build_state(
        status="running",
        steps=["Index rebuild started."],
        source_files=count_source_files(),
        indexed_documents=0,
        skipped_reindex=False,
        error="",
        started_at=datetime.utcnow().isoformat() + "Z",
        finished_at=None,
    )

    async def _run() -> None:
        try:
            with _index_build_lock:
                vectorstore, steps, source_files, indexed_documents, skipped_reindex = await asyncio.to_thread(
                    rebuild_vectorstore, force
                )
                _record_index_build_status(
                    status="idle",
                    steps=steps,
                    source_files=source_files,
                    indexed_documents=indexed_documents,
                    skipped_reindex=skipped_reindex,
                )
        except Exception as exc:
            _set_index_build_state(
                status="error",
                steps=[f"Index rebuild failed: {exc}"],
                error=str(exc),
                finished_at=datetime.utcnow().isoformat() + "Z",
            )

    loop = asyncio.get_running_loop()
    loop.create_task(_run())
    return {
        "status": "running",
        **_get_index_build_state(),
    }


def configure_llm_provider() -> None:
    """Wire OpenRouter-compatible env vars into the OpenAI client stack."""
    if get_llm_provider() != "openrouter" and not os.getenv("OPENROUTER_BASE_URL"):
        return

    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    base_url = get_openrouter_base_url()
    os.environ["OPENAI_API_BASE"] = base_url
    os.environ["OPENAI_BASE_URL"] = base_url


def load_ai_rules() -> str:
    """Load the markdown rules file used to steer assistant behavior."""
    global _AI_RULES_CACHE
    if _AI_RULES_CACHE is not None:
        return _AI_RULES_CACHE

    fallback_rules = (
        "Answer naturally and helpfully. Use local documents first, then web results if needed. "
        "Do not require specific wording from the user. Synthesize from retrieved context and avoid raw excerpts."
    )

    try:
        if RULES_FILE.exists():
            _AI_RULES_CACHE = RULES_FILE.read_text(encoding="utf-8").strip() or fallback_rules
        else:
            _AI_RULES_CACHE = fallback_rules
    except Exception as exc:
        print(f"[WARN] Failed to load AI rules: {exc}")
        _AI_RULES_CACHE = fallback_rules

    return _AI_RULES_CACHE


def format_chat_history(history: Sequence[ChatTurn]) -> str:
    """Format recent conversation turns for prompts and retrieval."""
    if not history:
        return ""

    lines: List[str] = []
    for turn in history[-MAX_HISTORY_TURNS:]:
        role = turn.role.strip().lower()
        content = turn.content.strip()
        if not content or role not in {"user", "assistant"}:
            continue
        lines.append(f"{role.capitalize()}: {content}")
    return "\n".join(lines)


def format_chat_summary(summary: str) -> str:
    """Normalize stored summary text before it is used in prompts."""
    return summary.strip()


def list_source_files() -> List[Path]:
    """List top-level files in DATA_DIR in a stable order."""
    if not DATA_DIR.exists():
        return []
    return sorted(path for path in DATA_DIR.iterdir() if path.is_file())


def snapshot_source_files() -> List[dict]:
    """Capture a cheap fingerprint for each source file."""
    snapshot: List[dict] = []
    for path in list_source_files():
        stat = path.stat()
        snapshot.append(
            {
                "name": path.name,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "ext": path.suffix.lower(),
            }
        )
    return snapshot


def build_index_config_signature() -> dict:
    """Return the index-relevant configuration knobs."""
    return {
        "version": INDEX_VERSION,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_model": os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small"),
    }


def compute_signature(payload: object) -> str:
    """Compute a stable hash for manifests and index state."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_index_manifest() -> dict:
    """Load the saved manifest if present."""
    global _INDEX_STATE_CACHE
    if _INDEX_STATE_CACHE is not None:
        return _INDEX_STATE_CACHE

    if not MANIFEST_FILE.exists():
        _INDEX_STATE_CACHE = {}
        return _INDEX_STATE_CACHE

    try:
        _INDEX_STATE_CACHE = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARN] Failed to read index manifest: {exc}")
        _INDEX_STATE_CACHE = {}

    return _INDEX_STATE_CACHE


def save_index_manifest(source_snapshot: List[dict], source_files: int, readable_documents: int, chunks: int) -> None:
    """Persist the current source fingerprint alongside the FAISS index."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": build_index_config_signature(),
        "source_signature": compute_signature(source_snapshot),
        "source_files": source_files,
        "readable_documents": readable_documents,
        "chunks": chunks,
        "source_snapshot": source_snapshot,
    }
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    global _INDEX_STATE_CACHE
    _INDEX_STATE_CACHE = manifest


def index_is_fresh() -> bool:
    """Check whether the stored FAISS index matches the current source files."""
    manifest = load_index_manifest()
    if not manifest or not (INDEX_DIR / "index.faiss").exists():
        return False
    current_snapshot = snapshot_source_files()
    current_manifest = {
        "config": build_index_config_signature(),
        "source_signature": compute_signature(current_snapshot),
    }
    return (
        manifest.get("config") == current_manifest["config"]
        and manifest.get("source_signature") == current_manifest["source_signature"]
    )


def _load_saved_vectorstore(embeddings: Any) -> Optional[FAISS]:
    global _vectorstore
    index_file = INDEX_DIR / "index.faiss"
    if not index_file.exists():
        return None

    try:
        _vectorstore = FAISS.load_local(
            str(INDEX_DIR),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        return _vectorstore
    except Exception as exc:
        print(f"[WARN] Failed to load saved FAISS index: {exc}")
        return None


@app.on_event("startup")
async def warm_vectorstore() -> None:
    """Schedule FAISS index warming in the background so startup does not block."""
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(asyncio.to_thread(_warm_vectorstore))
        print("[INFO] Scheduled background FAISS warmup.")
    except Exception as exc:
        print(f"[WARN] Failed to schedule warm vectorstore on startup: {exc}")


def _warm_vectorstore() -> None:
    embeddings = build_embeddings()
    if embeddings is None:
        return
    _load_saved_vectorstore(embeddings)


@app.get("/index-status")
async def index_status():
    """Return lightweight information about the current FAISS index state."""
    manifest = load_index_manifest()
    has_index = (INDEX_DIR / "index.faiss").exists()
    build_state = _get_index_build_state()
    return {
        "has_index": has_index,
        "is_fresh": index_is_fresh(),
        "source_files": manifest.get("source_files", 0),
        "readable_documents": manifest.get("readable_documents", 0),
        "chunks": manifest.get("chunks", 0),
        "config": manifest.get("config", build_index_config_signature()),
        **build_state,
    }


@app.post("/summarize-history", response_model=SummaryResponse)
async def summarize_history(request: SummaryRequest):
    """Summarize older conversation turns so follow-ups stay lightweight."""
    summary = summarize_chat_history(request.history)
    return SummaryResponse(summary=summary)


def load_documents() -> List[Document]:
    """Read supported files from DATA_DIR and return langchain Documents."""
    if not DATA_DIR.exists():
        return []

    docs: List[Document] = []
    source_paths = list_source_files()
    with concurrent.futures.ThreadPoolExecutor(max_workers=EXTRACTION_WORKERS) as executor:
        for doc in executor.map(load_document_for_path, source_paths):
            if doc is not None:
                docs.append(doc)

    return docs


def load_document_for_path(path: Path) -> Optional[Document]:
    """Load a single file into a Document or return None if unreadable."""
    ext = path.suffix.lower()
    try:
        if ext == ".txt":
            text = path.read_text(encoding="utf-8").strip()
        elif ext == ".pdf":
            reader = PyPDF2.PdfReader(str(path))
            text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
        elif ext == ".docx":
            doc = docx.Document(str(path))
            text = "\n".join(paragraph.text for paragraph in doc.paragraphs).strip()
        elif ext == ".xlsx":
            sheets = pd.read_excel(str(path), sheet_name=None, engine="openpyxl")
            parts = []
            for df in sheets.values():
                parts.extend(df.astype(str).fillna("").values.ravel().tolist())
            text = "\n".join(parts).strip()
        elif ext == ".epub":
            text = extract_epub_text(path)
        else:
            return None

        if not text:
            return None
        return Document(page_content=text, metadata={"source": path.stem, "path": str(path)})
    except Exception as exc:
        print(f"[WARN] Failed to load {path.name}: {exc}")
        return None


def count_source_files() -> int:
    """Count files in DATA_DIR that may be part of the knowledge base."""
    if not DATA_DIR.exists():
        return 0
    return len(list_source_files())


def extract_epub_text(path: Path) -> str:
    """Extract readable text from an EPUB archive."""
    parts: List[str] = []
    try:
        with zipfile.ZipFile(path) as archive:
            html_files = [
                name for name in archive.namelist()
                if name.lower().endswith((".xhtml", ".html", ".htm", ".xml"))
            ]
            for name in html_files:
                try:
                    raw = archive.read(name).decode("utf-8", errors="ignore")
                except Exception:
                    continue
                extractor = TextExtractor()
                extractor.feed(raw)
                text = extractor.get_text().strip()
                if text:
                    parts.append(text)
    except Exception as exc:
        print(f"[WARN] Failed to extract EPUB {path.name}: {exc}")

    return "\n".join(parts).strip()


def safe_filename(filename: str) -> str:
    """Keep only the base name and strip suspicious characters."""
    name = Path(filename).name.strip()
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return name or "uploaded_file"


def save_uploaded_files(files: Sequence[UploadFile]) -> List[str]:
    """Persist uploaded knowledge files into DATA_DIR."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    saved_files: List[str] = []

    for upload in files:
        filename = safe_filename(upload.filename or "uploaded_file")
        ext = Path(filename).suffix.lower()
        if ext not in _ALLOWED_UPLOAD_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {ext or 'unknown'}. Allowed: txt, pdf, docx, xlsx, epub.",
            )

        destination = DATA_DIR / filename
        with destination.open("wb") as buffer:
            shutil.copyfileobj(upload.file, buffer)
        saved_files.append(filename)

    return saved_files


def build_embeddings() -> Optional[OpenAIEmbeddings]:
    """Create embeddings only when the API key or provider is available."""
    configure_llm_provider()
    provider = get_llm_provider()

    if provider == "ollama":
        if OllamaEmbeddings is None:
            raise RuntimeError(
                "LLM_PROVIDER=ollama requires langchain-ollama to be installed. "
                "Install it via `pip install langchain-ollama` and restart the app."
            )
        base_url = get_ollama_base_url()
        if is_running_in_docker() and re.match(r"^https?://(?:127\.0\.0\.1|localhost)(?::\d+)?$", base_url):
            raise RuntimeError(
                "Ollama is configured to use localhost inside Docker. "
                "Inside a container, localhost refers to the container itself, not your host machine. "
                "If Ollama is running on the Docker host, set OLLAMA_BASE_URL=http://host.docker.internal:11434."
            )
        return OllamaEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
            base_url=base_url,
        )

    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    base_url = get_openrouter_base_url() if provider == "openrouter" else os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    return OpenAIEmbeddings(
        model=os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small"),
        api_key=api_key,
        base_url=base_url,
    )


def build_llm():
    """Create a chat model only when credentials are available."""
    global _llm
    if _llm is not None:
        return _llm

    provider = get_llm_provider()
    if provider == "ollama":
        if ChatOllama is None:
            raise RuntimeError(
                "LLM_PROVIDER=ollama requires langchain-ollama to be installed. "
                "Install it via `pip install langchain-ollama` and restart the app."
            )
        base_url = get_ollama_base_url()
        if is_running_in_docker() and re.match(r"^https?://(?:127\.0\.0\.1|localhost)(?::\d+)?$", base_url):
            raise RuntimeError(
                "Ollama is configured to use localhost inside Docker. "
                "Inside a container, localhost refers to the container itself, not your host machine. "
                "If Ollama is running on the Docker host, set OLLAMA_BASE_URL=http://host.docker.internal:11434."
            )
        _llm = ChatOllama(
            model=os.getenv("MODEL_NAME", "llama2"),
            temperature=0,
            base_url=base_url,
            validate_model_on_init=False,
        )
        return _llm

    configure_llm_provider()
    api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    base_url = get_openrouter_base_url() if provider == "openrouter" else os.getenv("OPENAI_API_BASE") or os.getenv("OPENAI_BASE_URL")
    _llm = ChatOpenAI(
        model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
        temperature=0,
        api_key=api_key,
        base_url=base_url,
    )
    return _llm


def build_retrieval_query(query: str, history: Sequence[ChatTurn], summary: str = "") -> str:
    """Combine the current question with recent conversation for retrieval."""
    summary_text = format_chat_summary(summary)
    history_text = format_chat_history(history)
    parts = []
    if summary_text:
        parts.append(f"Conversation summary: {summary_text}")
    if history_text:
        parts.append(f"Recent turns:\n{history_text}")
    if parts:
        parts.append(f"Current question: {query}")
        return "\n\n".join(parts)
    return query


def summarize_chat_history(history: Sequence[ChatTurn]) -> str:
    """Condense older turns into a compact memory block."""
    history_text = format_chat_history(history)
    if not history_text:
        return ""

    llm = build_llm()
    if llm is None:
        return history_text[-1200:]

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You compress chat history into a concise memory for future follow-up questions. "
                "Keep only facts, entities, preferences, and unresolved questions. "
                "Do not invent anything.",
            ),
            (
                "human",
                "Summarize this chat in 3-6 concise bullets or short sentences:\n\n{history}",
            ),
        ]
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"history": history_text}).strip()


def get_vectorstore() -> Optional[FAISS]:
    """Load an existing FAISS index or build one from the local data files."""
    global _vectorstore

    if _vectorstore is not None:
        return _vectorstore

    embeddings = build_embeddings()
    if embeddings is None:
        return None

    index_file = INDEX_DIR / "index.faiss"
    if index_file.exists():
        try:
            _vectorstore = FAISS.load_local(
                str(INDEX_DIR),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            if not index_is_fresh():
                _start_background_index_build(force=True)
            return _vectorstore
        except Exception as exc:
            print(f"[WARN] Failed to load FAISS index: {exc}")

    # If we do not have a valid index loaded, schedule a rebuild and allow
    # request handling to continue without blocking on a fresh index.
    _start_background_index_build(force=True)
    return None


def rebuild_vectorstore(force: bool = False) -> Tuple[Optional[FAISS], List[str], int, int, bool]:
    """Rebuild the FAISS index from the current contents of DATA_DIR."""
    global _vectorstore

    steps: List[str] = []
    embeddings = build_embeddings()
    if embeddings is None:
        steps.append("OpenRouter/OpenAI credentials were not available.")
        return None, steps, 0, 0, False

    source_snapshot = snapshot_source_files()
    source_files = len(source_snapshot)
    current_signature = compute_signature(source_snapshot)
    manifest = load_index_manifest()

    if not force and (INDEX_DIR / "index.faiss").exists() and manifest:
        if manifest.get("config") == build_index_config_signature() and manifest.get("source_signature") == current_signature:
            steps.append("Index is already up to date. Skipping rebuild.")
            try:
                _vectorstore = FAISS.load_local(
                    str(INDEX_DIR),
                    embeddings,
                    allow_dangerous_deserialization=True,
                )
                return _vectorstore, steps, source_files, int(manifest.get("readable_documents", 0)), True
            except Exception as exc:
                steps.append(f"Saved index exists, but loading it failed: {exc}")

    steps.append(f"Scanning {source_files} file(s) in data/...")

    raw_docs: List[Document] = []
    source_paths = list_source_files()
    with concurrent.futures.ThreadPoolExecutor(max_workers=EXTRACTION_WORKERS) as executor:
        for doc in executor.map(load_document_for_path, source_paths):
            if doc is not None:
                raw_docs.append(doc)

    if not raw_docs:
        _vectorstore = None
        steps.append("No readable content was extracted from the source files.")
        save_index_manifest(source_snapshot, source_files, 0, 0)
        return None, steps, source_files, 0, False

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    split_docs: List[Document] = []
    for doc in raw_docs:
        split_docs.extend(splitter.split_documents([doc]))

    if not split_docs:
        _vectorstore = None
        steps.append("Text extraction succeeded, but splitting produced no chunks.")
        save_index_manifest(source_snapshot, source_files, len(raw_docs), 0)
        return None, steps, source_files, len(raw_docs), False

    steps.append(f"Extracted {len(raw_docs)} readable document(s) and split them into {len(split_docs)} chunk(s).")
    steps.append("Creating embeddings...")
    try:
        _vectorstore = FAISS.from_documents(split_docs, embeddings)
    except Exception as exc:
        steps.append("Failed to create embeddings for the index.")
        steps.append(
            "If you are using Ollama, verify that the local Ollama server is reachable from Docker "
            "and that EMBEDDING_MODEL is a valid local Ollama embedding model name. "
            "For Docker host-local Ollama, set OLLAMA_BASE_URL=http://host.docker.internal:11434."
        )
        steps.append(f"Embedding error: {exc}")
        save_index_manifest(source_snapshot, source_files, len(raw_docs), 0)
        return None, steps, source_files, len(raw_docs), False

    steps.append("Saving FAISS index...")
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    _vectorstore.save_local(str(INDEX_DIR))
    save_index_manifest(source_snapshot, source_files, len(raw_docs), len(split_docs))
    steps.append("Index rebuild complete.")
    return _vectorstore, steps, source_files, len(raw_docs), False


def web_search(query: str) -> str:
    """Return a short web search summary using DuckDuckGo's HTML endpoint."""
    try:
        response = requests.get(
            "https://duckduckgo.com/html/",
            params={"q": query},
            timeout=5,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()
        results = parse_duckduckgo_results(response.text)
        if results:
            return results[0][1] or results[0][0]
    except Exception as exc:
        print(f"[WARN] Web search failed: {exc}")

    return ""


def parse_duckduckgo_results(html: str) -> List[Tuple[str, str]]:
    """Extract result URLs and snippets from DuckDuckGo HTML."""
    results: List[Tuple[str, str]] = []
    for match in re.finditer(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', html, re.IGNORECASE | re.DOTALL):
        href = unescape(match.group(1))
        title = re.sub(r"<.*?>", "", unescape(match.group(2))).strip()
        url = normalize_duckduckgo_url(href)
        if url:
            results.append((url, title))
    return results


def normalize_duckduckgo_url(href: str) -> str:
    """Resolve DuckDuckGo redirect URLs to their target."""
    if href.startswith("/l/?"):
        parsed = urlparse(href)
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        return unescape(target)
    return href


def fetch_web_documents(query: str, limit: int = 3) -> List[Document]:
    """Search the web and extract text from a small number of result pages."""
    try:
        response = requests.get(
            "https://duckduckgo.com/html/",
            params={"q": query},
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        response.raise_for_status()
    except Exception as exc:
        print(f"[WARN] Web search failed: {exc}")
        return []

    result_links = parse_duckduckgo_results(response.text)[:limit]
    web_docs: List[Document] = []
    for url, title in result_links:
        text = extract_page_text(url)
        if text:
            web_docs.append(Document(page_content=text, metadata={"source": url, "title": title}))
        elif title:
            web_docs.append(Document(page_content=title, metadata={"source": url, "title": title}))

    return web_docs


def extract_page_text(url: str) -> str:
    """Fetch a page and return a lightweight text extraction."""
    try:
        response = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        text = extract_visible_text(response.text)
        return text[:6000]
    except Exception as exc:
        print(f"[WARN] Failed to fetch {url}: {exc}")
        return ""


def extract_visible_text(html: str) -> str:
    """Remove obvious boilerplate and keep the readable text from a page."""
    cleaned = re.sub(r"(?is)<(script|style|noscript|svg|iframe).*?>.*?</\1>", " ", html)
    cleaned = re.sub(r"(?is)<header.*?>.*?</header>", " ", cleaned)
    cleaned = re.sub(r"(?is)<footer.*?>.*?</footer>", " ", cleaned)
    cleaned = re.sub(r"(?is)<nav.*?>.*?</nav>", " ", cleaned)
    cleaned = re.sub(r"(?is)<aside.*?>.*?</aside>", " ", cleaned)
    cleaned = re.sub(r"(?is)<(br|p|div|li|h1|h2|h3|h4|h5|h6|article|section)[^>]*>", "\n", cleaned)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = unescape(re.sub(r"\s+", " ", cleaned)).strip()
    return cleaned


def build_answer(
    query: str,
    context_docs: Sequence[Document],
    source_label: str,
    history: Sequence[ChatTurn],
    summary: str = "",
) -> str:
    """Generate an answer with the LLM or fall back to a context summary."""
    context = "\n\n".join(
        f"[{i + 1}] {doc.page_content}" for i, doc in enumerate(context_docs)
    )
    ai_rules = load_ai_rules()
    history_text = format_chat_history(history)
    summary_text = format_chat_summary(summary)

    llm = build_llm()
    if llm is not None:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful RAG assistant.\n\n"
                    "Follow these rules exactly:\n"
                    "{ai_rules}\n\n"
                    "Use the retrieved context, the conversation summary, and recent conversation to answer the user's question. "
                    "Synthesize naturally instead of quoting long passages or echoing chunks. "
                    "If the context is insufficient, say so plainly and do not invent facts.",
                ),
                (
                    "human",
                    "Conversation summary:\n{summary}\n\nRecent conversation:\n{history}\n\nQuestion: {query}\n\nContext from {source_label}:\n{context}\n\n"
                    "Write a clear, natural answer that fits the question, the summary, and any follow-up context. "
                    "Mention the source type briefly at the end if it helps clarity.",
                ),
            ]
        )
        chain = prompt | llm | StrOutputParser()
        return chain.invoke(
            {
                "query": query,
                "context": context or "No context found.",
                "source_label": source_label,
                "ai_rules": ai_rules,
                "history": history_text or "No prior conversation.",
                "summary": summary_text or "No prior summary.",
            }
        )

    if not context_docs:
        return f"No {source_label} context was found for that question."

    excerpt = context_docs[0].page_content[:1200]
    return (
        f"Here is the best answer I can infer from the {source_label} context:\n"
        f"{excerpt}\n\n"
        f"Source type: {source_label}"
    )


@app.post("/reindex")
@app.post("/reindex/")
async def reindex():
    """Schedule a rebuild of the local FAISS index from DATA_DIR."""
    try:
        build_state = _start_background_index_build(force=True)
        return {
            "status": "started" if build_state["build_status"] == "running" else "idle",
            "message": "Index rebuild is running in the background.",
            "indexed_documents": build_state["build_indexed_documents"],
            "source_files": build_state["build_source_files"],
            "steps": build_state["build_steps"],
            "skipped_reindex": build_state["build_skipped_reindex"],
            "build_status": build_state["build_status"],
        }
    except HTTPException:
        raise
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"detail": f"Reindex failed: {exc}"},
        )


@app.post("/upload", response_model=UploadResponse)
@app.post("/upload/", response_model=UploadResponse)
async def upload(files: List[UploadFile] = File(...)):
    """Upload knowledge files, store them in DATA_DIR, and rebuild the index."""
    try:
        if not files:
            raise HTTPException(status_code=400, detail="At least one file is required")

        saved_files = save_uploaded_files(files)
        build_state = _start_background_index_build(force=False)
        steps = [f"Saved {len(saved_files)} uploaded file(s) to data/."] + build_state["build_steps"]
        return UploadResponse(
            status="started",
            saved_files=saved_files,
            indexed_documents=build_state["build_indexed_documents"],
            steps=steps,
            skipped_reindex=build_state["build_skipped_reindex"],
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(FRONTEND_DIR / "index.html")


@app.post("/chat")
async def chat(request: QueryRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    history = request.history or []
    summary = format_chat_summary(request.summary)
    retrieval_query = build_retrieval_query(query, history, summary)
    vectorstore = get_vectorstore()
    docs = []
    if vectorstore:
        try:
            docs = vectorstore.similarity_search(retrieval_query, k=request.top_k)
        except AssertionError as exc:
            print(
                "[ERROR] FAISS dimension mismatch during similarity_search; scheduling index rebuild.",
                exc,
            )
            _start_background_index_build(force=True)
            docs = []
        except Exception as exc:
            print(f"[ERROR] Unexpected error during similarity_search: {exc}")
            _start_background_index_build(force=True)
            docs = []
    if docs:
        return {
            "answer": build_answer(query, docs, "local files", history, summary),
            "sources": [doc.metadata.get("source") for doc in docs],
            "source_type": "local",
        }

    web_docs = fetch_web_documents(query, limit=min(request.top_k, DEFAULT_WEB_LIMIT))
    if web_docs:
        return {
            "answer": build_answer(query, web_docs, "web results", history, summary),
            "sources": [doc.metadata.get("source") for doc in web_docs],
            "source_type": "web",
        }

    return {
        "answer": "I could not find matching content in the local files or the web.",
        "sources": [],
        "source_type": "none",
    }
