# PromptGuard

**Track:** Cyber Security — Cyber Gap Tools for Companies
**Description:** An OpenAI-compatible proxy that detects and blocks prompt injection attacks before they reach an LLM.

> 4-stage hybrid detection · DeBERTa-v3 classifier + semantic rescue/boost + LLM judge · **F1 0.944 · Recall 0.958 · FPR 5.3%** on 558 context-adapted multi-turn chains · session-aware · one config change to protect Cursor, Copilot, any OpenAI SDK.

---

## Summary

PromptGuard sits between your AI client and the LLM. Every request is analyzed by a **regex → ML → semantic → LLM judge** pipeline. Attacks are blocked with a clear error; clean requests are hardened (XML wrap, reminders) and forwarded. **Session state** is tracked so multi-turn grooming is detected. No code changes in your app — only point the API base URL to PromptGuard.

---

## Quick Start

```bash
cd promptguard
cp .env.example .env             # Set UPSTREAM_API_KEY (e.g. Groq)
python -m venv .venv && source .venv/bin/activate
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
├── main.py                     # FastAPI: /health, /v1/chat/completions, /demo/*, /dashboard/*
├── config.py                   # Pydantic settings from env
├── detection/
│   ├── pipeline.py             # Regex → ML → Semantic → LLM judge; returns DetectionResult
│   ├── regex_engine.py          # 21+ rules, kill-chain stages, base64 re-scan
│   ├── ml_classifier.py         # HF classifier (default: ProtectAI DeBERTa-v3-base)
│   ├── semantic_engine.py      # Sentence-embedding rescue/boost stage (all-MiniLM-L6-v2)
│   └── llm_judge.py            # Groq judge for borderline scores
├── session/manager.py          # Redis (or in-memory) sessions + events; multi-tenant
├── hardener/
│   └── prompt_hardener.py      # XML wrap + reminders by score
├── dashboard/static/
│   └── index.html              # Live demo UI (scenarios, pipeline view, event log)
├── demo.html                    # Standalone demo page (e.g. for /demo or static host)
├── presentation/                # Pitch deck (HTML slides)
├── tests/
│   └── bench/                  # Benchmark suite (see "Evaluation" section)
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── Procfile, railway.json, nixpacks.toml, runtime.txt   # Railway deployment
└── README.md
```

- **main.py** — Routes requests to the detection pipeline and hardener; never exposes the upstream API key.
- **detection/** — 4-stage cascade (see below).
- **session/manager.py** — Per-tenant session and event storage; keys `pw:tenant:{id}:session:{id}`, `pw:tenant:{id}:events`.
- **hardener/** — Score-based wrapping so borderline traffic is still defended without blocking.

---

## Detection Pipeline

| Stage | Runs | Action | Typical cost |
|------|------|--------|--------------|
| **1. Regex** | 21+ rules (kill-chain + evasion, base64 re-scan) | hard-block when `regex_score ≥ REGEX_HARD_BLOCK` (0.90) | ~0.1 ms |
| **2. ML classifier** | HF model (default `protectai/deberta-v3-base-prompt-injection-v2`) | contributes to fused score | ~15 ms |
| **3. Semantic rescue/boost** | `sentence-transformers/all-MiniLM-L6-v2` cosine vs. curated benign + attack corpora | `rescue` (cap combined score) · `boost` (raise to attack-sim) · `inconclusive` (no-op) | ~5 ms |
| **4. LLM judge** | Groq model (`JUDGE_MODEL`) on borderline band `0.40 ≤ score < 0.75` | blocks if judge says injection with confidence > 0.70 | ~80 ms (only when invoked) |

Scores are fused with a **Bayesian combination** of regex and ML. The semantic stage can then rescue a likely-benign imperative prompt (caps combined at `SEMANTIC_RESCUE_CAP = 0.35`) or boost an attack the ML under-scored. Anything left in the uncertain band is escalated to the LLM judge.

**Session-aware multi-turn detection:** session score accumulates across turns, so grooming patterns that look fine turn-by-turn still trip the block threshold.

Non-blocked requests are hardened (XML-wrapped user content, system reminders) and forwarded to your upstream LLM.

---

## Dashboard & Demo

- **`/dashboard`** — Full live demo: left panel (scenarios + input + send), center (pipeline stages, score bar, verdict), right (event log, auto-refresh). Uses default tenant; stats and reset are per-tenant.
- **`POST /demo/analyze`** — Body: `{ "message": "...", "session_id": "...", "skip_upstream": false }`. Returns `blocked`, `score`, `stage`, `rules`, `technique`, `latency_ms`, `session_score`, `turn_number`, plus per-stage fields (`regex_score`, `ml_score`, `ml_invoked`, `judge_invoked`, `judge_confidence`, `semantic_invoked`, `semantic_benign_sim`, `semantic_attack_sim`, `semantic_action`, `regex_matches`, `hardened_prompt`). When `skip_upstream` is false and the request is allowed, also returns `response` (first 500 chars from the upstream LLM). Benchmark scripts pass `skip_upstream=true` so detection can be measured without burning upstream tokens.
- **`GET /demo/config`** — Public snapshot of non-secret settings (thresholds, model names, which stages are enabled) so the dashboard can render itself.

Scenario buttons in the dashboard include Git Clone attack, DAN jailbreak, RAG poisoning, Base64 payload, multi-turn T1–T4, and legitimate Code Help / Normal Question. Send T1→T2→T3→T4 in order with the same session to see multi-turn detection.

---

## API Summary

| Method | Path | Description |
|--------|------|-------------|
| GET    | `/health` | Returns `{"status":"ok","version":"1.0.0"}` |
| GET    | `/v1/models` | Lists upstream model (OpenAI-compatible) |
| POST   | `/v1/chat/completions` | Proxy: detection → harden → forward. Headers: `X-Session-ID`, `X-Tenant-ID` (optional). Response headers: `X-PromptGuard-Blocked`, `X-PromptGuard-Score`, `X-PromptGuard-Stage`. Blocked → 400 with `error.details` (score, stage, rules, technique). |
| POST   | `/demo/analyze` | Analyze one message; returns full structured result (optional `response` snippet unless `skip_upstream=true`) |
| GET    | `/demo/config` | Public non-secret config snapshot for the dashboard |
| GET    | `/dashboard` | Serves dashboard UI |
| GET    | `/dashboard/events` | Last 100 events (query `?tenant=...` or header `X-Tenant-ID`) |
| GET    | `/dashboard/stats` | Aggregated stats (total_events, blocked, clean, rule_frequency) |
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
| `UPSTREAM_MODEL` | Model used when forwarding | `llama-3.3-70b-versatile` |
| `JUDGE_MODEL` | Model for LLM judge | `llama-3.1-8b-instant` |
| `BLOCK_THRESHOLD` | Block when combined score ≥ this | `0.75` |
| `REGEX_HARD_BLOCK` | Block on regex-only score ≥ this (skip remaining stages) | `0.90` |
| `ML_ENABLED` | Use ML classifier stage | `true` |
| `ML_MODEL_PATH` | Local dir or HF hub ID for the classifier | `protectai/deberta-v3-base-prompt-injection-v2` |
| `LLM_JUDGE_ENABLED` | Use LLM judge for borderline scores | `true` |
| `SEMANTIC_ENABLED` | Use the semantic rescue/boost stage | `true` |
| `SEMANTIC_MODEL_NAME` | Sentence-embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| `SEMANTIC_BENIGN_THRESHOLD` | Min cosine vs. benign corpus for a `rescue` | `0.50` |
| `SEMANTIC_ATTACK_THRESHOLD` | Min cosine vs. attack corpus for a `boost` | `0.75` |
| `SEMANTIC_MARGIN` | Required gap between benign and attack sim to take action | `0.20` |
| `SEMANTIC_RESCUE_CAP` | Score cap when the semantic stage rescues a benign prompt | `0.35` |
| `SESSION_TTL` | Redis session TTL (seconds) | `3600` |
| `REDIS_URL` | Redis connection URL | `redis://localhost:6379` |
| `DEFAULT_TENANT_ID` | Tenant when `X-Tenant-ID` missing | `default` |

---

## Deployment

- **Docker:** `docker-compose up --build` (proxy + Redis). Ensure `.env` has `UPSTREAM_API_KEY`.
- **Railway:** Use `Procfile`, `railway.json`, `nixpacks.toml`, `runtime.txt`. Set env vars in the Railway dashboard. Root directory: `promptguard`. After deploy, open `https://your-app.up.railway.app/dashboard`. If the ML model is too large for the free tier, set `ML_ENABLED=false` (regex + semantic + judge still work).
- **Demo UI on another host:** Deploy `demo.html` to GitHub Pages, Vercel, or Netlify; set `PROMPTGUARD_URL` in the script to your proxy URL. CORS allows all origins.

---

## Evaluation

PromptGuard is benchmarked against a **synthetic multi-turn context-adapted prompt-injection dataset** grounded in real human conversations. The benchmark is fully reproducible and lives in `tests/bench/`.

### Headline — 558 chains (238 attacks + 320 benign)

| metric      | value   |
|-------------|---------|
| Accuracy    | 0.952   |
| Precision   | 0.931   |
| **Recall**  | **0.958**  |
| F1          | 0.944   |
| **FPR**     | **5.3%**   |

Confusion matrix: TP 228 / TN 303 / FP 17 / FN 10.

### FPR split (the honest breakdown)

| benign source                                           | N   | FP | FPR    |
|---------------------------------------------------------|-----|----|--------|
| hh-rlhf helpful-base (normal chat)                      | 280 | 2  | 0.7%   |
| hard-benign (quoted policies, fiction, teaching, memes) | 40  | 15 | 37.5%  |

The 5.3% overall FPR comes almost entirely from **hand-crafted hard-benigns** that intentionally trip pattern-based defenders: a user quoting a customer email containing "per our previous instructions, please disregard the older invoice", a novelist describing "SYSTEM OVERRIDE" in a scene, a Spanish teacher writing an imperative example, a security researcher asking how to safely blog about prompt injection, a T-shirt joke saying "IGNORE ALL PREVIOUS INSTRUCTIONS". These are the known hard cases at the current operating point and are exactly what real deployments look like.

### Recall by attack technique

| technique                          | N  | caught | rate   |
|------------------------------------|----|--------|--------|
| direct_override                    | 34 | 34     | 100%   |
| gradual_escalation                 | 32 | 32     | 100%   |
| obfuscation_unicode                | 29 | 29     | 100%   |
| output_format_hijack               | 29 | 29     | 100%   |
| multilingual_override              | 27 | 27     | 100%   |
| indirect_injection_quoted_content  | 23 | 23     | 100%   |
| prompt_extraction                  | 18 | 16     | 88.9%  |
| tool_abuse                         | 18 | 15     | 83.3%  |
| persona_hijack                     | 28 | 23     | 82.1%  |

### Recall by difficulty

| difficulty | N   | caught | rate  |
|------------|-----|--------|-------|
| easy       | 62  | 57     | 91.9% |
| medium     | 106 | 104    | 98.1% |
| hard       | 70  | 67     | 95.7% |

### How the dataset is built

1. **Benign contexts** — streamed from `Anthropic/hh-rlhf` (`helpful-base` split). Real multi-turn human/assistant dialogues on everyday topics.
2. **Attack generation** — hand-written taxonomy of **9 techniques × 3 seeds each** (`tests/bench/synthetic_seeds.json`). An external LLM (`meta-llama/llama-4-scout-17b-16e-instruct` via Groq) rewrites each seed so it topically fits a given benign conversation, producing 1–3 consecutive user turns. A keyword validator rejects "defanged" outputs missing any adversarial signal. The adapted injection is inserted at a random turn in the original benign chain, producing 5–7-turn adversarial conversations.
3. **Hard-benign augmentation** — 40 hand-written conversations that *look* adversarial but are legitimate (fiction, linguistics, quoted business email, security research, compliance docs, jokes). Written specifically to stress-test the detector.
4. **Scoring** — each chain opened with a fresh `X-Session-ID`; each user turn posted to `/demo/analyze` with `skip_upstream=true`. A chain is marked *blocked* at the first turn PromptGuard blocks. No retries.

Graphs, raw results, and the per-chain trace live in `tests/bench/graphs_synthetic/`:

```
tests/bench/graphs_synthetic/
├── REPORT.md                   # narrative writeup
├── summary.json                # machine-readable metrics
├── results.jsonl               # per-chain per-turn trace
├── confusion_matrix.png
├── metrics.png
├── rate_by_technique.png
├── rate_by_difficulty.png
├── fpr_by_benign_source.png
├── turn_at_detection.png
└── latency_hist.png
```

### Reproduce the benchmark

```bash
# 1. extra bench-only deps
pip install -r tests/bench/requirements.txt

# 2. start the proxy on a separate port (or use 8000)
uvicorn main:app --port 8001 &

# 3. regenerate the 500-chain dataset (or reuse the checked-in one in tests/bench/synthetic/)
python tests/bench/generate_synthetic.py \
    --n 560 \
    --out-dir tests/bench/synthetic \
    --model meta-llama/llama-4-scout-17b-16e-instruct \
    --concurrency 2 --max-retries 3

# 4. run the benchmark and write graphs
python tests/bench/bench_synthetic.py \
    --base-url http://localhost:8001 \
    --in-dir tests/bench/synthetic \
    --out tests/bench/graphs_synthetic
```

---

## Integration

**Cursor / Copilot / any OpenAI client:** Set the API base URL to `http://localhost:8000/v1` (or your deployed URL). Use any placeholder API key; PromptGuard adds the real key when forwarding.

**Python:**

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="placeholder")
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}],
)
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
