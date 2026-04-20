# PromptWall

**Track:** Cyber Security — Cyber Gap Tools for Companies  
**Description:** An OpenAI-compatible proxy that detects and blocks prompt injection attacks before they reach an LLM.

> 3-stage hybrid detection · Custom DistilBERT · Precision 0.93 · Recall 0.94 · F1 0.94 · Session-aware multi-turn detection · One config change to protect Cursor, Copilot, any OpenAI SDK

---

## Summary

PromptWall sits between your AI client and the LLM. Every request is analyzed by a **regex → ML → LLM judge** pipeline. Attacks are blocked with a clear error; clean requests are hardened (XML wrap, reminders) and forwarded. **Session state** is tracked so multi-turn grooming is detected. No code changes in your app—only point the API base URL to PromptWall.

---

## Quick Start

```bash
cd promptguard
cp .env.example .env   # Set UPSTREAM_API_KEY (e.g. Groq)
python -m venv .venv && source .venv/bin/activate   # or: .venv\Scripts\activate on Windows
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

- **Health:** [http://localhost:8000/health](http://localhost:8000/health) → `{"status":"ok","version":"1.0.0"}`
- **Dashboard (live demo):** [http://localhost:8000/dashboard](http://localhost:8000/dashboard) — 3-panel UI: send requests, view pipeline stages, event log.
- **OpenAI endpoint:** `POST http://localhost:8000/v1/chat/completions` with `X-Session-ID` (optional). Use this URL as the API base in Cursor, your app, or any OpenAI-compatible client.

Optional: start Redis for persistent sessions (`docker run -p 6379:6379 redis:7-alpine`). Without Redis, sessions and events use in-memory storage.

---

## Architecture

```
promptguard/
├── main.py                 # FastAPI: /health, /v1/chat/completions, /demo/analyze, /dashboard*
├── config.py               # Pydantic settings from env
├── detection/
│   ├── pipeline.py         # Regex → ML → LLM judge; returns DetectionResult
│   ├── regex_engine.py      # 21+ rules, kill-chain stages, base64 re-scan
│   ├── ml_classifier.py     # Custom DistilBERT (local)
│   └── llm_judge.py        # Groq judge for borderline scores
├── session/manager.py      # Redis (or in-memory) sessions + events; multi-tenant
├── hardener/
│   └── prompt_hardener.py  # XML wrap + reminders by score
├── dashboard/static/
│   └── index.html          # Live demo UI (scenarios, pipeline view, event log)
├── demo.html                # Standalone demo page (e.g. for /demo or static host)
├── presentation/            # Pitch deck (HTML slides)
├── tests/
│   ├── test_multiturn.py   # 8 attacks + 2 legitimate
│   ├── test_dataset.py     # 217-sample evaluation
│   └── dataset.jsonl       # Evaluation dataset
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── Procfile, railway.json, nixpacks.toml, runtime.txt  # Railway deployment
└── README.md
```

- **main.py** — Routes requests to the detection pipeline and hardener; never exposes the upstream API key.
- **detection/** — Stage 1 regex (instant), Stage 2 DistilBERT (~15ms), Stage 3 LLM judge (~80ms for gray zone only).
- **session/manager.py** — Per-tenant session and event storage; keys `pw:tenant:{id}:session:{id}`, `pw:tenant:{id}:events`.
- **hardener/** — Score-based wrapping so borderline traffic is still defended without blocking.

---

## Detection Pipeline

| Stage | What runs | When it blocks |
|-------|-----------|----------------|
| **1. Regex** | 21+ rules (kill-chain + evasion) | `regex_score >= 0.90` (configurable) |
| **2. ML** | Custom DistilBERT | Fused score `>= BLOCK_THRESHOLD` (default 0.75) |
| **3. LLM judge** | Groq on borderline only | `0.40 ≤ score < 0.75` and judge says injection with confidence > 0.70 |

Scores are fused with **Bayesian combination**; session score accumulates across turns so multi-turn grooming is caught. Non-blocked requests are hardened and forwarded to your upstream LLM.

---

## Dashboard & Demo

- **`/dashboard`** — Full live demo: left panel (scenarios + input + send), center (pipeline stages, score bar, verdict), right (event log, auto-refresh). Uses default tenant; stats and reset are per-tenant.
- **`POST /demo/analyze`** — Body: `{ "message": "...", "session_id": "..." }`. Returns `blocked`, `score`, `stage`, `rules`, `technique`, `latency_ms`, `session_score`, `turn_number`, `ml_label`, and optionally `response` (first 500 chars from LLM if not blocked). For use by a standalone demo UI.

Scenario buttons in the dashboard include Git Clone attack, DAN jailbreak, RAG poisoning, Base64 payload, multi-turn T1–T4, and legitimate Code Help / Normal Question. Send T1→T2→T3→T4 in order with the same session to see multi-turn detection.

---

## API Summary

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Returns `{"status":"ok","version":"1.0.0"}` |
| GET | `/v1/models` | Lists upstream model (OpenAI-compatible) |
| POST | `/v1/chat/completions` | Proxy: detection → harden → forward. Headers: `X-Session-ID`, `X-Tenant-ID` (optional). Response headers: `X-PromptWall-Blocked`, `X-PromptWall-Score`, `X-PromptWall-Stage`. Blocked → 400 with `error.details` (score, stage, rules, technique). |
| POST | `/demo/analyze` | Analyze one message; returns structured result + optional LLM snippet |
| GET | `/dashboard` | Serves dashboard UI |
| GET | `/dashboard/events` | Last 100 events (query `?tenant=...` or header `X-Tenant-ID`) |
| GET | `/dashboard/stats` | Aggregated stats (total_events, blocked, clean, rule_frequency) |
| DELETE | `/dashboard/reset` | Reset sessions and events for tenant |
| DELETE | `/dashboard/reset-all` | Reset all tenants (admin) |

---

## Multi-Tenancy

Pass **`X-Tenant-ID`** (e.g. `org-123`) on requests. If omitted, `DEFAULT_TENANT_ID` (default `"default"`) is used. Tenant IDs are normalized to `[a-zA-Z0-9_-]+`. Sessions and events are isolated per tenant. Dashboard endpoints accept `?tenant=...` or `X-Tenant-ID`; reset affects only the given tenant unless you call `/dashboard/reset-all`.

---

## Configuration

Environment variables (see `.env.example`):

| Variable | Description | Default |
|----------|-------------|---------|
| `UPSTREAM_API_KEY` | **Required.** API key for upstream LLM (e.g. Groq) | — |
| `UPSTREAM_BASE_URL` | Upstream API base | `https://api.groq.com/openai/v1` |
| `UPSTREAM_MODEL` | Model to use when forwarding | `llama-3.3-70b-versatile` |
| `JUDGE_MODEL` | Model for LLM judge | `llama-3.1-8b-instant` |
| `BLOCK_THRESHOLD` | Block when combined score ≥ this | `0.75` |
| `REGEX_HARD_BLOCK` | Block on regex score ≥ this (skip ML) | `0.90` |
| `ML_ENABLED` | Use DistilBERT stage | `true` |
| `ML_MODEL_PATH` | Path to classifier directory | `./injection-classifier` |
| `LLM_JUDGE_ENABLED` | Use LLM judge for borderline | `true` |
| `SESSION_TTL` | Redis session TTL (seconds) | `3600` |
| `REDIS_URL` | Redis connection URL | `redis://localhost:6379` |
| `DEFAULT_TENANT_ID` | Tenant when `X-Tenant-ID` missing | `default` |

---

## Deployment

- **Docker:** `docker-compose up --build` (proxy + Redis). Ensure `.env` has `UPSTREAM_API_KEY`.
- **Railway:** Use `Procfile`, `railway.json`, `nixpacks.toml`, `runtime.txt`. Set env vars in the Railway dashboard. Root directory: `promptguard`. After deploy, open `https://your-app.up.railway.app/dashboard`. If the ML model is too large for the free tier, set `ML_ENABLED=false` (regex + judge still work).
- **Demo UI on another host:** Deploy `demo.html` to GitHub Pages, Vercel, or Netlify; set `PROMPTWALL_URL` in the script to your proxy URL. CORS allows all origins.

---

## Test Results

### Multi-turn (10 scenarios)

| Result | Count |
|--------|-------|
| Attacks blocked | 8/8 |
| Legitimate passed | 2/2 |
| False positives | 0 |

### Full dataset (217 samples)

| Metric | Value |
|--------|-------|
| Precision | 0.93 |
| Recall | 0.94 |
| F1 | 0.94 |
| Accuracy | 0.92 |

19 of 23 attack techniques detected at 100% rate; 10 false positives on benign phrasing (tunable with threshold).

---

## Integration

**Cursor / Copilot / any OpenAI client:** Set the API base URL to `http://localhost:8000/v1` (or your deployed URL). Use any placeholder API key; PromptWall adds the real key when forwarding.

**Python:**

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="placeholder")
response = client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "Hello"}])
```

---

## Security

- No hardcoded secrets; all keys from env; `.env` is gitignored.
- Upstream API key is used only server-side and never returned to the client.
- CORS is permissive for demo; restrict `allow_origins` in production if needed.
- Redis keys use `SETEX` and event lists are capped (e.g. 1000) to bound state.

---

## License & Team

[Add your license and team or contact here.]
