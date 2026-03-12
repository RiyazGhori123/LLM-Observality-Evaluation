# LLM Observability & Evaluation Platform

## 1) Project Title
**LLM Observability & Evaluation Platform**

A lightweight production-oriented platform for monitoring LLM calls, persisting prompt/response traces, evaluating response quality using embedding similarity, flagging potential hallucinations, and visualizing operational metrics in a Streamlit dashboard.

---

## 2) Project Overview
As LLM applications move to production, teams need more than raw model outputs—they need **traceability**, **quality signals**, and **operational visibility**.

This project addresses that by combining:
- A **FastAPI backend** for inference + logging + evaluation APIs.
- A **PostgreSQL persistence layer** for request logs and evaluation outcomes.
- An **evaluation engine** using OpenAI embeddings + cosine similarity.
- A **Streamlit dashboard** for real-time observability.

The platform helps engineers answer:
- Are responses becoming lower quality?
- Which interactions look hallucinated?
- What are our latency and token trends?
- Which model/deployment is performing best?

---

## 3) Key Features
- Prompt → response generation through OpenAI-compatible chat completions.
- Automatic logging of:
  - prompt
  - response
  - model/deployment
  - input/output tokens
  - latency
  - timestamp
- Embedding-based evaluation pipeline:
  - prompt embedding vs response embedding
  - cosine similarity score
  - configurable hallucination heuristic (currently threshold-based)
- REST endpoints for:
  - request history
  - summary stats
  - model-level stats
  - hallucinated/failed response retrieval
- Streamlit dashboard for monitoring quality + performance trends.

---

## 4) System Architecture

```text
┌────────────────────┐
│  User / Operator   │
└─────────┬──────────┘
          │ Prompt
          ▼
┌─────────────────────────────┐
│ FastAPI API (app/main.py)   │
│  POST /                     │
└───────┬─────────────────────┘
        │
        ├──────────────► LLM Service (app/llm_service.py)
        │                - Calls OpenAI-compatible endpoint
        │                - Measures latency
        │                - Counts tokens
        │
        ├──────────────► Evaluation Service (app/evaluation_service.py)
        │                - Embeddings for prompt & response
        │                - Cosine similarity
        │                - Hallucination flag
        │
        └──────────────► CRUD + SQLAlchemy (app/crud.py)
                         - Save request_logs
                         - Save evaluations
                         - Query analytics
                                   │
                                   ▼
                         PostgreSQL (request_logs, evaluations)
                                   ▲
                                   │
                     Streamlit Dashboard (app/dashboard.py)
                     - Calls analytics endpoints
                     - Displays metrics/tables
```

---

## 5) Tech Stack
- **Backend API:** FastAPI, Uvicorn
- **Data Access:** SQLAlchemy, psycopg2
- **LLM Integration:** OpenAI Python SDK (OpenAI-compatible/Azure-compatible endpoint pattern)
- **Evaluation:** OpenAI Embeddings + scikit-learn cosine similarity + NumPy
- **Token Accounting:** tiktoken
- **Dashboard/UI:** Streamlit, pandas, requests
- **Config:** python-dotenv

---

## 6) Project Structure

```bash
.
├── app/
│   ├── main.py                # FastAPI app and endpoints
│   ├── llm_service.py         # LLM call + token usage + latency measurement
│   ├── evaluation_service.py  # Embedding similarity + hallucination flagging
│   ├── crud.py                # DB write/read/query helpers
│   ├── models.py              # SQLAlchemy models (request_logs, evaluations)
│   ├── database.py            # Engine/session/base setup
│   ├── dashboard.py           # Streamlit observability dashboard
│   ├── schemas.py             # Pydantic request schema(s)
│   └── __init__.py
├── requirements.txt
└── README.md
```

---

## 7) Installation Guide

### Prerequisites
- Python 3.10+
- PostgreSQL database
- OpenAI API key (or OpenAI-compatible endpoint credentials)

### Steps
```bash
git clone <your-repo-url>
cd LLM_Obervability_Model_Evaluation
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install streamlit pandas requests scikit-learn numpy
```

> Note: `streamlit`, `pandas`, `requests`, `scikit-learn`, and `numpy` are used in code but not currently pinned in `requirements.txt`.

---

## 8) Environment Setup (`.env` variables)
Create a `.env` file in repo root:

```env
# OpenAI-compatible API base URL (example: Azure OpenAI endpoint)
endpoint=https://<your-endpoint>/openai/v1/

# API key used by OpenAI client
OPENAI_API_KEY=<your_api_key>

# Chat model deployment/model name
deployment_name=<your_model_or_deployment_name>

# Recommended (if refactoring database.py to read from env)
DATABASE_URL=postgresql://<user>:<password>@<host>/<db>?sslmode=require
```

### Important
Current `app/database.py` uses a hardcoded connection string. For production readiness, move this to `DATABASE_URL` env configuration.

---

## 9) Running the Backend (FastAPI)

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open API docs:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

---

## 10) Running the Dashboard (Streamlit)

In a separate terminal (with backend running):

```bash
streamlit run app/dashboard.py
```

Default URL:
- `http://localhost:8501`

---

## 11) API Endpoints Overview

| Method | Endpoint | Description |
|---|---|---|
| POST | `/` | Generate response, log request, run evaluation |
| GET | `/logs` | Fetch latest request logs |
| GET | `/stats/summary` | Aggregate total requests, avg latency, token totals |
| GET | `/stats/model` | Per-model request count + avg latency |
| GET | `/evaluation/summary` | Avg similarity + hallucination count |
| GET | `/evaluation/hallucination` | List records flagged as hallucinations |
| GET | `/evaluation/failures` | List low-similarity evaluations |

### Example Request (generate response)
```bash
curl -X POST "http://127.0.0.1:8000/?prompt=Explain%20retrieval-augmented%20generation"
```

### Example Response
```json
{
  "response": "Retrieval-augmented generation (RAG) combines search and generation...",
  "input_tokens": 6,
  "output_tokens": 42,
  "latency": 1.238,
  "similarity": 0.812,
  "hallucination": 0
}
```

### Example Request (evaluation summary)
```bash
curl "http://127.0.0.1:8000/evaluation/summary"
```

### Example Response
```json
{
  "average_similarity_score": 0.734,
  "hallucination_count": 12,
  "total_evaluations": 87
}
```

---

## 12) Evaluation Methodology
The quality evaluation flow uses embedding similarity:

1. Generate embedding for the **prompt**.
2. Generate embedding for the **LLM response**.
3. Compute **cosine similarity** between the two vectors.
4. Apply threshold rule:
   - similarity `< 0.5` → `hallucination_flag = 1`
   - otherwise `hallucination_flag = 0`

### Notes
- This is a practical baseline heuristic for semantic alignment.
- In production, consider richer evaluators (ground-truth checks, RAG attribution, policy checks, LLM-as-judge ensembles).

---

## 13) Observability Metrics
The platform currently tracks:

- **Latency (seconds):** end-to-end LLM call duration.
- **Input Tokens:** token count for user prompt.
- **Output Tokens:** token count for generated completion.
- **Similarity Score:** semantic alignment proxy between prompt and response.
- **Hallucination Flag:** binary risk indicator based on similarity threshold.

These metrics enable performance analysis, anomaly detection, and quality monitoring over time.

---

## 14) Example Workflow
1. User submits prompt from dashboard (or API client).
2. Backend sends prompt to model deployment.
3. Response returned with token and latency measurements.
4. Backend stores request log in PostgreSQL.
5. Evaluation engine computes similarity + hallucination flag.
6. Evaluation record stored in PostgreSQL.
7. Dashboard refreshes summary stats, model stats, hallucinations, and failures.

---

## 15) Future Improvements
- Move all runtime config to environment variables (especially DB URL).
- Add Alembic migrations and schema versioning workflow.
- Add authentication (API keys/JWT) and RBAC for dashboard access.
- Add tracing (OpenTelemetry), structured logs, and alerting hooks.
- Add time-series dashboards (latency/token/similarity trends).
- Add richer evaluation dimensions (factuality, toxicity, policy compliance).
- Add automated tests and CI pipelines.
- Containerize with Docker + compose stack for local one-command startup.

---

## 16) Contribution Guidelines
Contributions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Make focused changes with clear commit messages.
4. Validate locally (API + dashboard).
5. Open a pull request with:
   - problem statement
   - implementation details
   - testing notes

Recommended standards:
- Format/lint Python code.
- Keep endpoints backward-compatible where possible.
- Add/update docs for user-facing behavior changes.

---

## 17) License
No license file is currently included.

For open-source distribution, add a `LICENSE` file (MIT, Apache-2.0, or your preferred license) and update this section accordingly.

---

## Quick Start (TL;DR)

```bash
# 1) Install deps
pip install -r requirements.txt
pip install streamlit pandas requests scikit-learn numpy

# 2) Configure env
cp .env .env.local  # optional backup
# edit .env with endpoint / key / deployment_name

# 3) Start backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 4) Start dashboard
streamlit run app/dashboard.py
```

Then test:
- API docs: `http://127.0.0.1:8000/docs`
- Dashboard: `http://localhost:8501`
