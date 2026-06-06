# RAG Chatbot (FastAPI + FAISS + Ollama)

A lightweight Retrieval-Augmented Generation (RAG) chatbot using FastAPI, LangChain, FAISS, and optional local Ollama LLM/embeddings.

**Quick Start (Docker)**

- Copy environment example and edit: `cp .env.example .env` and fill values.
- Build and run with Docker Compose:

```
docker compose build --no-cache
docker compose up -d
```

- API:
  - `POST /reindex` — start index rebuild (runs in background)
  - `GET /index-status` — check index build status
  - `POST /chat` — ask the chatbot

Examples (host):
```
curl -s -X POST http://127.0.0.1:8000/reindex -H 'Content-Type: application/json' -d '{}' 
curl -s http://127.0.0.1:8000/index-status | jq .
curl -s -X POST http://127.0.0.1:8000/chat -H 'Content-Type: application/json' -d '{"query":"hello"}'
```

**Environment / .env notes**

- Copy `.env.example` to `.env` and set values.
- Important variables:
  - `LLM_PROVIDER`: `ollama`, `openrouter`, or `openai`.
  - `OLLAMA_BASE_URL`: when running the app in Docker but Ollama on the host, set to `http://host.docker.internal:11434` (or let the app auto-rewrite `localhost` if applicable).
  - `EMBEDDING_MODEL`: local Ollama embedding model name (e.g. `nomic-embed-text`) when using Ollama.
  - `MODEL_NAME`: model used for chat responses when `LLM_PROVIDER=ollama`.

**Docker + Host Ollama**

- Containers cannot reach `127.0.0.1` of the host. Use `host.docker.internal` (Docker Compose includes `extra_hosts: ["host.docker.internal:host-gateway"]`).
- Ensure your Ollama process binds to an interface reachable by Docker (bind to `0.0.0.0` or use a proxy) and that macOS firewall allows connections on port `11434`.

**Dependencies and compatibility**

- `numpy<2` is required to avoid FAISS/NumPy 2 ABI issues. Requirements are pinned in `requirements.txt`.
- `faiss-cpu` is used for the vector store.

**Reindexing / FAISS troubleshooting**

- If you see errors like "Server disconnected without sending a response" during indexing, the embedding service (Ollama) is not reachable or the provided `EMBEDDING_MODEL` is invalid.
- If you see FAISS dimension mismatch errors during similarity search (`AssertionError` in faiss), try removing existing FAISS files and re-running the rebuild:

```
# on host (project root)
rm -rf faiss_index/*
curl -X POST http://127.0.0.1:8000/reindex -H 'Content-Type: application/json' -d '{}'
```

- Tail container logs for realtime info:

```
docker compose logs --follow rag-chatbot
```

**When using local Ollama**

- Verify reachability from inside the container:

```
docker compose exec -T rag-chatbot python3 -c "import requests,os; print(os.getenv('OLLAMA_BASE_URL')); print(requests.get(os.getenv('OLLAMA_BASE_URL')).status_code)"
```

- If `host.docker.internal` resolves but connection fails, configure Ollama to listen on a network interface reachable by Docker or run Ollama in Docker.

**Key files**

- App entry: [app/main.py](app/main.py)
- Docker Compose: [docker-compose.yml](docker-compose.yml)
- Environment example: [.env.example](.env.example)

**Ignore / secrets**

- `.env` and local data are ignored by `.gitignore`.

**Add knowledge (data/)**

- Place your knowledge files in the `data/` directory in the project root. These files are the sources that will be indexed for retrieval.
- Supported formats: plain text (`.txt`), HTML (`.html`), EPUB (`.epub`), and PDF (`.pdf`). If a file contains binary metadata or DRM (e.g., purchased eBooks with DRM), it may not be readable.
- Recommended: keep each logical document as a single file (e.g., `policy.txt`, `manual.epub`, `notes.html`). The indexer will split large documents into chunks automatically.
- After adding or changing files in `data/`, trigger a rebuild:

```
rm -rf faiss_index/*
curl -s -X POST http://127.0.0.1:8000/reindex -H 'Content-Type: application/json' -d '{}'
```

- Monitor progress with:

```
curl -s http://127.0.0.1:8000/index-status | jq .
docker compose logs --follow rag-chatbot
```

- Avoid placing secrets or PII in `data/` unless you want them indexed. If you accidentally add sensitive files, remove them and re-run the rebuild.

