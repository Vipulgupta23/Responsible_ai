# API-First Hybrid A2A Multi-Agent Benchmark

This project implements a deployable hybrid Agent2Agent benchmark system around the Northwind SQLite sample database.

## What is included

- Public `orchestrator` API
- Public `marketplace` API with redacted agent metadata
- Private `sales_agent` and `catalog_agent` APIs
- JWT-based auth for users and service-to-service calls
- A2A orchestration and non-A2A baseline paths
- Benchmark scoring for token estimates, latency, and accuracy

## Architecture

- `app/orchestrator/main.py`: public control plane
- `app/marketplace/main.py`: public marketplace/catalog
- `app/agents/sales_agent/main.py`: private sales agent
- `app/agents/catalog_agent/main.py`: private catalog agent
- `app/baseline/monolith.py`: monolithic non-A2A baseline

## Database

The Northwind SQLite file is not committed here. Download it with:

```bash
python scripts/download_db.py
```

Source:

- Repository: https://github.com/jpwhite3/northwind-SQLite3
- Direct DB download: https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db

## Run locally

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Download the database:

```bash
python scripts/download_db.py
```

3. Ensure Ollama is running and the model is pulled:

```bash
ollama pull qwen2.5:1.5b
```

4. Start the private agents:

```bash
python scripts/run_local_agents.py
```

5. Start the orchestrator:

```bash
python scripts/run_orchestrator.py
```

6. Start the marketplace if needed:

```bash
uvicorn app.marketplace.main:app --host 127.0.0.1 --port 8001
```

## Authenticate and query

Create a token:

```bash
curl -X POST http://127.0.0.1:8000/auth/token \
  -H "Content-Type: application/json" \
  -d '{"username":"demo","scopes":["orchestrate"]}'
```

Call the orchestrator:

```bash
curl -X POST http://127.0.0.1:8000/orchestrate \
  -H "Authorization: Bearer YOUR_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"query":"Which product generated the most revenue?","mode":"a2a","conversation_id":"demo"}'
```

Run the benchmark:

```bash
python scripts/run_benchmarks.py
```

## Free hosting model

Use free hosting only for the public control plane:

- deploy `app/orchestrator/main.py` as a public API
- deploy `app/marketplace/main.py` as a public API
- keep private agent APIs local or on a private network with Ollama

This preserves real A2A calls with private agent-card URLs while avoiding paid GPU hosting.

## Deploy to Render

The project is now deployment-ready for the public control plane.

Important:

- Render expects `render.yaml` at the repo root, and this project now includes it.
- The deployed `marketplace-api` and `orchestrator-api` can be public.
- The private agents are still expected to run somewhere reachable by the orchestrator.
- If `SALES_AGENT_URL` and `CATALOG_AGENT_URL` are not reachable from Render, `/orchestrate` will not work remotely.

### What you need before deploying

1. Put this project in a GitHub, GitLab, or Bitbucket repository.
2. Push the code.
3. Create a Render account and connect that Git provider.
4. In Render, create a Blueprint from the repo root `render.yaml`.

### Required environment variables on Render

- `ORCHESTRATOR_URL`
- `MARKETPLACE_URL`
- `SALES_AGENT_URL`
- `CATALOG_AGENT_URL`
- optionally `OLLAMA_BASE_URL` if your agents are reachable through a remote Ollama-backed setup

### Reality check

This architecture can deploy the public control plane for free, but the private agents still need to live somewhere reachable:

- local machine with a tunnel
- private network
- another hosted service

Without that, the public marketplace will work, but the public orchestrator will not be able to complete live A2A queries.
