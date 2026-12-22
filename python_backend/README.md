# DupDetect AI Backend

Minimal FastAPI backend foundation for extending **DupDetect** into **DupDetect AI**.

> This milestone provides only the FastAPI skeleton and `GET /health` endpoint. Document extraction, embeddings, FAISS, RAG, and LLM features are not included yet.

## Prerequisites

- The existing Python virtual environment at the repository root (`.venv/`). Do not create a second virtual environment.

## 1. Activate the Existing Virtual Environment

From the repository root (`D:\Project\Duplicate-File-Detector\Duplicate-File-Detector`):

```powershell
.\.venv\Scripts\Activate.ps1
```

## 2. Install Requirements

With `.venv` activated:

```powershell
pip install -r python_backend/requirements.txt
```

## 3. Start the FastAPI Server

From `python_backend/` (with `.venv` activated):

```powershell
cd python_backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Alternatively, from the repository root:

```powershell
uvicorn app.main:app --app-dir python_backend --reload --host 127.0.0.1 --port 8000
```

The server binds to `127.0.0.1` so it is only reachable locally.

## 4. Test the Health Endpoint

In a second terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Or with `curl.exe`:

```powershell
curl.exe http://127.0.0.1:8000/health
```

Expected JSON response:

```json
{
  "status": "healthy",
  "service": "DupDetect AI Backend",
  "version": "0.1.0"
}
```

Interactive OpenAPI docs are also available while the server is running at `http://127.0.0.1:8000/docs`.
