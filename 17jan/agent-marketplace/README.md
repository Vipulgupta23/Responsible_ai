# Agent Marketplace

A local-first AI agent marketplace with:

- React + Vite + Tailwind frontend
- Python FastAPI backend
- Ollama-powered public agents
- JWT-protected A2A orchestration for private Northwind specialists
- benchmark comparison for A2A vs baseline

## Structure

```text
agent-marketplace/
  backend/
    app/
    benchmarks/
    cards/
  frontend/
```

## Agents

Public direct agents:

- Code Assistant
- Resume Analyzer
- Research Summarizer

Private A2A specialists:

- Northwind Sales Agent
- Northwind Catalog Agent

## Features

- Marketplace cards with rich agent-card details
- Demo JWT authentication and authorization
- Public `POST /agent/:id/run` surface for all cards
- Private internal A2A task endpoints for specialist agents
- Public orchestrator endpoint for multi-agent routing
- Benchmark endpoint comparing A2A and baseline modes

## Local setup

### 1. Install Ollama

Download Ollama from [ollama.com/download](https://ollama.com/download).

### 2. Pull the model

```bash
ollama pull qwen2.5:1.5b
```

### 3. Make sure the Northwind DB exists

The backend defaults to the workspace file at:

```text
/Users/vipul/Documents/responsive/17jan/data/northwind.db
```

If you want a different location, set `NORTHWIND_DB_PATH` in `backend/.env`.

### 4. Run the backend

```bash
cd /Users/vipul/Documents/responsive/17jan/agent-marketplace/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload --port 3001
```

Backend runs on `http://localhost:3001`.

### 5. Run the frontend

```bash
cd /Users/vipul/Documents/responsive/17jan/agent-marketplace/frontend
npm install
cp .env.example .env
npm run dev
```

Frontend runs on `http://localhost:5173`.

## How to use it

Open `http://localhost:5173`.

The UI will:

- fetch the marketplace registry
- request a demo bearer token from `POST /auth/token`
- let you run any marketplace card directly
- let you inspect full agent-card metadata before deciding
- run the benchmark comparison from the benchmark panel

## Backend API

Public endpoints:

- `GET /health`
- `POST /auth/token`
- `GET /marketplace/agents`
- `GET /marketplace/orchestrator`
- `GET /agents`
- `GET /agent/:id`
- `POST /agent/:id/run`
- `POST /orchestrate`
- `POST /benchmark/run`

Private internal endpoints:

- `GET /internal/agents/:id/card`
- `POST /internal/agents/:id/tasks`

## Example API usage

### Get a token

```bash
curl -X POST http://localhost:3001/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username":"demo","scopes":["run:agent","orchestrate","benchmark:run"]}'
```

### Run a public direct agent

```bash
curl -X POST http://localhost:3001/agent/code-assistant/run \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"input":"Write a JavaScript debounce helper."}'
```

### Run a private A2A specialist through the public surface

```bash
curl -X POST http://localhost:3001/agent/sales_agent/run \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"input":"Which customer placed the most orders?"}'
```

### Run the orchestrator directly

```bash
curl -X POST http://localhost:3001/orchestrate \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"Which product generated the most revenue?","mode":"a2a","conversation_id":"demo-1"}'
```

### Run the benchmark comparison

```bash
curl -X POST http://localhost:3001/benchmark/run \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"mode":"both","question_file":"questions.json"}'
```

## Testing

Backend:

```bash
cd /Users/vipul/Documents/responsive/17jan
./venv/bin/python -m pytest agent-marketplace/backend/tests
```

Frontend:

```bash
cd /Users/vipul/Documents/responsive/17jan/agent-marketplace/frontend
npm test -- --run
```

## Deployment

### Backend on Render

1. Push `agent-marketplace/` to GitHub.
2. Deploy `agent-marketplace/render.yaml` as a Render Blueprint, or create a Python web service for `backend/`.
3. Use:
   - build command: `pip install -r requirements.txt`
   - start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
4. Set env vars:
   - `PORT`
   - `OLLAMA_BASE_URL`
   - `OLLAMA_MODEL`
   - `CORS_ORIGIN`
   - `JWT_SECRET`
   - `JWT_ISSUER`
   - `NORTHWIND_DB_PATH`
   - `INTERNAL_BASE_URL`

Important:

- Render can host the public control plane.
- Live inference still requires `OLLAMA_BASE_URL` to be reachable from Render.
- The default architecture is hybrid: public frontend/backend, local or separately reachable Ollama.

### Frontend on Vercel

1. Import `frontend/` as a Vercel project.
2. Set `VITE_API_BASE_URL` to your Render backend URL.
3. Build command: `npm run build`
4. Output directory: `dist`

## Hybrid deployment note

This project is deployable, but free hosting works best in hybrid mode:

- frontend deployed publicly
- backend deployed publicly
- private specialist agents protected behind the backend
- Ollama local by default unless you provide a reachable remote inference endpoint
