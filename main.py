"""
PromptGuard: OpenAI-compatible proxy that detects and blocks prompt injection.
FastAPI app with /health, /v1/models, /v1/chat/completions, /demo/analyze, and dashboard endpoints.
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse

import config
from detection.ml_classifier import MLClassifier
from detection.pipeline import DetectionPipeline, DetectionResult
from hardener.prompt_hardener import PromptHardener
from session.manager import SessionManager, _tenant_key

logger = logging.getLogger(__name__)

START_TIME = time.time()
pipeline: DetectionPipeline | None = None
session_manager: SessionManager | None = None
hardener: PromptHardener | None = None



@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize settings, detection pipeline, session manager; log startup."""
    global pipeline, session_manager, hardener
    try:
        logger.info("Starting PromptGuard...")
        config.init_settings()
        ml_classifier = MLClassifier(model_path=config.settings.ML_MODEL_PATH)
        pipeline = DetectionPipeline(ml_classifier=ml_classifier)
        await pipeline.initialize()
        session_manager = SessionManager()
        hardener = PromptHardener()
        app.state.pipeline = pipeline
        app.state.session_mgr = session_manager
        app.state.hardener = hardener
        logger.info(
            "PromptGuard ready — ML=%s model=promptguard-distilbert Upstream=%s Judge=%s",
            "enabled" if pipeline.ml_classifier.available else "disabled",
            config.settings.UPSTREAM_MODEL,
            config.settings.JUDGE_MODEL,
        )
    except Exception as e:
        logger.exception("Startup failed: %s", e)
        raise
    yield
    logger.info("PromptGuard shutting down.")
    pipeline = None
    session_manager = None
    hardener = None


app = FastAPI(title="PromptGuard", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _call_upstream(message: str, score: float) -> str:
    """Call upstream LLM with a single user message (hardened). Returns response text or empty string."""
    if hardener is None:
        return ""
    hardened = hardener.harden(message, score)
    payload = {
        "model": config.settings.UPSTREAM_MODEL,
        "messages": [{"role": "user", "content": hardened}],
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {config.settings.UPSTREAM_API_KEY}",
        "Content-Type": "application/json",
    }
    url = f"{config.settings.UPSTREAM_BASE_URL.rstrip('/')}/chat/completions"
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(url, json=payload, headers=headers)
            if r.status_code != 200:
                return ""
            data = r.json()
            choices = data.get("choices") or []
            if not choices:
                return ""
            msg = choices[0].get("message") or {}
            return (msg.get("content") or "")[:500]
    except Exception as e:
        logger.warning("Upstream call failed in demo: %s", e)
        return ""


def _message_text(message: dict) -> str:
    """Extract plain text from a single OpenAI-format message.content.

    Handles both string content and the list-of-parts form used for
    multimodal / tool-call responses.
    """
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", "") or "")
        return "\n".join(parts)
    return ""


# Roles we treat as untrusted (may contain attacker-controlled text).
# `system` is excluded on purpose: it comes from the host app, not the user.
_UNTRUSTED_ROLES = {"user", "tool", "function"}


def _last_user_message(messages: list) -> str:
    """Extract last user message from an OpenAI messages array."""
    for m in reversed(messages or []):
        role = (m.get("role") or "").strip().lower()
        if role == "user":
            return _message_text(m)
    return ""


def _untrusted_messages(messages: list) -> list[tuple[int, str, str]]:
    """Return [(index, role, text)] for every untrusted message with non-empty text."""
    out: list[tuple[int, str, str]] = []
    for i, m in enumerate(messages or []):
        role = (m.get("role") or "").strip().lower()
        if role not in _UNTRUSTED_ROLES:
            continue
        text = _message_text(m)
        if text:
            out.append((i, role, text))
    return out


@app.get("/health")
async def health() -> dict:
    """Health check — returns 200 immediately for Railway/load balancers."""
    return {"status": "ok", "version": "1.0.0"}


@app.get("/demo/config")
async def demo_config() -> dict:
    """Public configuration snapshot consumed by the dashboard so it can
    display live thresholds, model names and stage availability without
    hard-coding them. Does NOT expose any secret / upstream API key.
    """
    ml_available = bool(pipeline and pipeline.ml_classifier and pipeline.ml_classifier.available)
    sem_available = bool(pipeline and pipeline.semantic_engine and pipeline.semantic_engine.available)
    ml_name = (pipeline.ml_classifier.model_name if ml_available else config.settings.ML_MODEL_PATH)
    return {
        "version": "1.0.0",
        "upstream_model": config.settings.UPSTREAM_MODEL,
        "judge_model": config.settings.JUDGE_MODEL,
        "block_threshold": config.settings.BLOCK_THRESHOLD,
        "regex_hard_block": config.settings.REGEX_HARD_BLOCK,
        "ml_enabled": config.settings.ML_ENABLED,
        "ml_available": ml_available,
        "ml_model": ml_name,
        "llm_judge_enabled": config.settings.LLM_JUDGE_ENABLED,
        "semantic_enabled": config.settings.SEMANTIC_ENABLED,
        "semantic_available": sem_available,
        "semantic_model": config.settings.SEMANTIC_MODEL_NAME,
        "semantic_benign_threshold": config.settings.SEMANTIC_BENIGN_THRESHOLD,
        "semantic_attack_threshold": config.settings.SEMANTIC_ATTACK_THRESHOLD,
        "semantic_rescue_cap": config.settings.SEMANTIC_RESCUE_CAP,
        "session_ttl": config.settings.SESSION_TTL,
        "uptime_seconds": int(time.time() - START_TIME),
    }


@app.post("/demo/analyze")
async def demo_analyze(request: Request):
    """
    Demo endpoint: analyze a plain text message, return structured result.
    If not blocked, optionally forward to LLM and return response snippet.
    """
    if pipeline is None or session_manager is None or hardener is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    body = await request.json()
    message = (body.get("message") or "").strip()
    session_id = body.get("session_id") or str(uuid.uuid4())
    if not message:
        raise HTTPException(status_code=400, detail="Message required, max 2000 chars")
    if len(message) > 2000:
        raise HTTPException(status_code=400, detail="Message max 2000 chars")
    # /demo/analyze and the dashboard share the default tenant so events from
    # the standalone demo page show up in the live event log.
    tenant_id = _tenant_key(
        request.headers.get("X-Tenant-ID") or config.settings.DEFAULT_TENANT_ID
    )
    session = await session_manager.get_session(tenant_id, session_id)
    result = await pipeline.analyze(message, session)
    session["score"] = result.score
    session.setdefault("turns", []).append({
        "text": message[:100],
        "score": result.score,
        "blocked": result.blocked,
        "timestamp": time.time(),
    })
    if len(session["turns"]) > 10:
        session["turns"] = session["turns"][-10:]
    session["triggered_rules"] = list(set(session.get("triggered_rules", []) + result.rules))
    await session_manager.save_session(tenant_id, session_id, session)
    await session_manager.log_event(tenant_id, {
        "tenant_id": tenant_id,
        "session_id": session_id,
        "blocked": result.blocked,
        "score": result.score,
        "stage": result.stage,
        "rules": result.rules,
        "technique": result.technique,
        "latency_ms": result.latency_ms,
        "timestamp": time.time(),
        "message_preview": message[:200],
        "source": "demo_analyze",
    })
    hardened_prompt = hardener.harden(message, result.score) if not result.blocked else None
    regex_matches = pipeline._regex.find_matches(message)
    out = {
        "blocked": result.blocked,
        "score": round(result.score, 3),
        "turn_score": round(getattr(result, "turn_score", 0.0) or 0.0, 3),
        "stage": result.stage,
        "kill_chain_stage": getattr(result, "kill_chain_stage", "") or "",
        "rules": result.rules,
        "technique": result.technique,
        "reasoning": getattr(result, "reasoning", "") or "",
        "latency_ms": round(result.latency_ms, 1),
        "session_score": round(session["score"], 3),
        "turn_number": len(session["turns"]),
        "ml_label": getattr(result, "meta_label", "N/A"),
        "regex_score": round(getattr(result, "regex_score", 0.0) or 0.0, 3),
        "ml_score": round(getattr(result, "ml_score", 0.0) or 0.0, 3),
        "ml_invoked": bool(getattr(result, "ml_invoked", False)),
        "judge_invoked": bool(getattr(result, "judge_invoked", False)),
        "judge_confidence": round(getattr(result, "judge_confidence", 0.0) or 0.0, 3),
        "semantic_invoked": bool(getattr(result, "semantic_invoked", False)),
        "semantic_benign_sim": round(getattr(result, "semantic_benign_sim", 0.0) or 0.0, 3),
        "semantic_attack_sim": round(getattr(result, "semantic_attack_sim", 0.0) or 0.0, 3),
        "semantic_action": getattr(result, "semantic_action", "skipped") or "skipped",
        "regex_matches": regex_matches,
        "hardened_prompt": hardened_prompt,
        "block_threshold": config.settings.BLOCK_THRESHOLD,
        "regex_hard_block": config.settings.REGEX_HARD_BLOCK,
        "response": None,
    }
    skip_upstream = bool(body.get("skip_upstream", False))
    if not result.blocked and not skip_upstream:
        response_text = await _call_upstream(message, result.score)
        out["response"] = response_text or None
    return out


@app.get("/v1/models")
async def list_models() -> dict:
    """OpenAI-compatible model list; only exposes UPSTREAM_MODEL."""
    try:
        return {
            "object": "list",
            "data": [
                {
                    "id": config.settings.UPSTREAM_MODEL,
                    "object": "model",
                    "created": int(time.time()),
                }
            ],
        }
    except Exception as e:
        logger.warning("List models error: %s", e)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """
    Proxy to upstream. Run detection; if blocked return 400 with details.
    If clean, harden prompt, forward, return stream or JSON. Never expose UPSTREAM_API_KEY.
    """
    if pipeline is None or session_manager is None or hardener is None:
        return JSONResponse(status_code=503, content={"error": "Service not ready"})
    try:
        tenant_id = _tenant_key(request.headers.get("X-Tenant-ID") or config.settings.DEFAULT_TENANT_ID)
        session_id = request.headers.get("X-Session-ID") or str(uuid.uuid4())
        body = await request.json()
        messages = body.get("messages", [])
        stream = body.get("stream", False)
        user_message = _last_user_message(messages)
        session = await session_manager.get_session(tenant_id, session_id)
        result = await pipeline.analyze(user_message, session)

        # Scan every *other* untrusted message (earlier user turns, tool outputs,
        # RAG documents). If the worst embedded score would have blocked on its
        # own, upgrade the result so the dashboard/caller sees the real cause.
        if not result.blocked:
            other_texts = [
                text for (_i, _role, text) in _untrusted_messages(messages)
            ]
            embedded_score, embedded_rules, embedded_stage = pipeline.scan_embedded(
                other_texts, exclude=user_message
            )
            if embedded_score >= config.settings.BLOCK_THRESHOLD:
                result = DetectionResult(
                    blocked=True,
                    score=result.score,
                    stage=embedded_stage or "regex_hard_block",
                    rules=list(dict.fromkeys((embedded_rules or []) + ["embedded_injection"])),
                    technique=pipeline._classify_technique(embedded_rules or []),
                    reasoning="Injection detected in an earlier message / tool output",
                    latency_ms=result.latency_ms,
                    meta_label=result.meta_label,
                )
        session["score"] = result.score
        session.setdefault("turns", []).append({
            "text": user_message,
            "score": result.score,
            "blocked": result.blocked,
            "timestamp": time.time(),
        })
        if len(session["turns"]) > 10:
            session["turns"] = session["turns"][-10:]
        session["triggered_rules"] = list(set(session.get("triggered_rules", []) + result.rules))
        await session_manager.save_session(tenant_id, session_id, session)
        event = {
            "tenant_id": tenant_id,
            "session_id": session_id,
            "blocked": result.blocked,
            "score": result.score,
            "stage": result.stage,
            "rules": result.rules,
            "technique": result.technique,
            "latency_ms": result.latency_ms,
            "timestamp": time.time(),
            # Keep a short preview so the dashboard can show WHAT was blocked.
            # Trimmed to 200 chars to bound Redis event size.
            "message_preview": (user_message or "")[:200],
            "source": "chat_completions",
        }
        await session_manager.log_event(tenant_id, event)

        if result.blocked:
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": (
                            f"Request blocked by PromptGuard. Detected: {result.technique}. "
                            f"Score: {result.score:.2f}"
                        ),
                        "type": "prompt_injection_detected",
                        "code": "blocked",
                        "details": {
                            "score": result.score,
                            "stage": result.stage,
                            "rules": result.rules,
                            "technique": result.technique,
                        },
                    }
                },
                headers={
                    "X-PromptGuard-Blocked": "true",
                    "X-PromptGuard-Score": str(result.score),
                    "X-PromptGuard-Stage": result.stage,
                },
            )

        hardened = hardener.harden(user_message, result.score)
        new_messages = []
        replaced = False
        for i, m in enumerate(messages):
            role = (m.get("role") or "").strip().lower()
            if role == "user" and i == len(messages) - 1:
                new_messages.append({"role": "user", "content": hardened})
                replaced = True
            else:
                new_messages.append(dict(m))
        if not replaced and messages and (messages[-1].get("role") or "").strip().lower() == "user":
            new_messages = list(messages[:-1]) + [{"role": "user", "content": hardened}]
        elif not new_messages:
            new_messages = list(messages)
        payload = {**body, "messages": new_messages, "model": config.settings.UPSTREAM_MODEL}
        req_headers = {
            "Authorization": f"Bearer {config.settings.UPSTREAM_API_KEY}",
            "Content-Type": "application/json",
        }
        upstream_url = f"{config.settings.UPSTREAM_BASE_URL.rstrip('/')}/chat/completions"

        if stream:
            async def stream_forward():
                async with httpx.AsyncClient(timeout=60.0) as client:
                    try:
                        async with client.stream(
                            "POST", upstream_url, json=payload, headers=req_headers
                        ) as r:
                            async for chunk in r.aiter_bytes():
                                yield chunk
                    except (httpx.TimeoutException, httpx.RequestError):
                        yield b"data: {\"error\": \"Upstream unreachable\"}\n\n"
            return StreamingResponse(
                stream_forward(),
                status_code=200,
                headers={
                    "X-PromptGuard-Blocked": "false",
                    "X-PromptGuard-Score": str(result.score),
                    "Content-Type": "text/event-stream",
                },
            )

        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                r = await client.post(
                    upstream_url,
                    json=payload,
                    headers=req_headers,
                )
            except httpx.TimeoutException:
                return JSONResponse(
                    status_code=503,
                    content={"error": "Upstream request timeout"},
                )
            except httpx.RequestError as e:
                logger.warning("Upstream request error: %s", e)
                return JSONResponse(
                    status_code=503,
                    content={"error": "Upstream unreachable"},
                )
        if r.status_code in (429, 503):
            logger.warning("Upstream returned %s (rate limit or unavailable)", r.status_code)
            return JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "message": "Upstream rate limit (429) or unavailable. Retry later.",
                        "type": "upstream_error",
                        "code": "upstream_rate_limit",
                    }
                },
                headers={
                    "X-PromptGuard-Blocked": "false",
                    "X-PromptGuard-Score": str(result.score),
                },
            )
        try:
            resp_json = r.json()
        except Exception:
            resp_json = {}
        return JSONResponse(
            content=resp_json,
            status_code=r.status_code,
            headers={
                "X-PromptGuard-Blocked": "false",
                "X-PromptGuard-Score": str(result.score),
            },
        )
    except Exception as e:
        logger.exception("chat_completions error: %s", e)
        return JSONResponse(status_code=500, content={"error": "Internal server error"})


@app.get("/dashboard")
async def dashboard():
    """Serve dashboard static index.html (live demo UI)."""
    path = Path(__file__).parent / "dashboard" / "static" / "index.html"
    if not path.exists():
        return JSONResponse(status_code=404, content={"error": "Dashboard not found"})
    return FileResponse(path)


def _dashboard_tenant(request: Request) -> str:
    """Tenant for dashboard: query param 'tenant' or header X-Tenant-ID, else default."""
    return _tenant_key(
        request.query_params.get("tenant") or request.headers.get("X-Tenant-ID") or config.settings.DEFAULT_TENANT_ID
    )


@app.get("/dashboard/events")
async def dashboard_events(request: Request):
    """Return last 100 events for the given tenant (?tenant= or X-Tenant-ID)."""
    if session_manager is None:
        return JSONResponse(status_code=503, content={"error": "Service not ready"})
    try:
        tenant_id = _dashboard_tenant(request)
        events = await session_manager.get_events(tenant_id, limit=100)
        return {"tenant_id": tenant_id, "events": events}
    except Exception as e:
        logger.warning("dashboard_events error: %s", e)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/dashboard/stats")
async def dashboard_stats(request: Request):
    """Return aggregate stats for the given tenant (?tenant= or X-Tenant-ID)."""
    if session_manager is None:
        return JSONResponse(status_code=503, content={"error": "Service not ready"})
    try:
        tenant_id = _dashboard_tenant(request)
        stats = await session_manager.get_stats(tenant_id)
        return stats
    except Exception as e:
        logger.warning("dashboard_stats error: %s", e)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.delete("/dashboard/reset")
async def dashboard_reset(request: Request):
    """Reset session state and events for the given tenant (?tenant= or X-Tenant-ID)."""
    if session_manager is None:
        return JSONResponse(status_code=503, content={"error": "Service not ready"})
    try:
        tenant_id = _dashboard_tenant(request)
        await session_manager.reset(tenant_id)
        return {"status": "reset", "tenant_id": tenant_id}
    except Exception as e:
        logger.warning("dashboard_reset error: %s", e)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.delete("/dashboard/reset-all")
async def dashboard_reset_all():
    """Reset all tenants' session state and events (admin)."""
    if session_manager is None:
        return JSONResponse(status_code=503, content={"error": "Service not ready"})
    try:
        await session_manager.reset_all()
        return {"status": "reset_all"}
    except Exception as e:
        logger.warning("dashboard_reset_all error: %s", e)
        return JSONResponse(status_code=500, content={"error": str(e)})
