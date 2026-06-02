"""
FastAPI HTTP service for the MobUpps app recommendation system.

Endpoints
---------
GET /health
    Returns {"status": "ok"} once the model is ready, {"status": "loading"}
    during startup. Always HTTP 200 so orchestrators can poll cleanly.

GET /recommend?user_id=<str>&n=<int>
    Returns {"user_id": ..., "recommendations": ["a_001", ...]}.
    n must be between 1 and 100 (inclusive).
    Unknown user_ids return popularity-based recommendations (no crash).
    Invalid parameters return HTTP 422 with a structured error body.

Logging
-------
Every request emits one JSON line to stdout:
    {"timestamp": ..., "level": "INFO", "logger": "service.access",
     "message": "request", "method": "GET", "path": "/recommend",
     "query": "user_id=u_001&n=5", "status_code": 200, "duration_ms": 12.3}

Startup
-------
The FastAPI lifespan hook loads data from DATA_DIR (env var, default "/data")
and trains the model before the server begins accepting requests.
"""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import JSONResponse

from src.data_loader import load_data
from src.recommender import HybridRecommender

# ---------------------------------------------------------------------------
# Structured JSON logger
# ---------------------------------------------------------------------------

_STANDARD_LOG_ATTRS = frozenset({
    "name", "msg", "args", "created", "relativeCreated", "levelno",
    "levelname", "pathname", "filename", "module", "funcName", "lineno",
    "exc_info", "exc_text", "stack_info", "msecs", "thread", "threadName",
    "process", "processName", "message", "taskName",
})


class _JSONFormatter(logging.Formatter):
    """Formats every LogRecord as a single JSON line."""

    def format(self, record: logging.LogRecord) -> str:
        # formatMessage populates record.message
        record.message = record.getMessage()
        payload: dict = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.message,
        }
        # Merge any extra fields injected via logging.info(..., extra={...})
        for key, val in record.__dict__.items():
            if key not in _STANDARD_LOG_ATTRS:
                payload[key] = val
        return json.dumps(payload, default=str)


def _configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(_JSONFormatter())
    logging.root.setLevel(logging.INFO)
    logging.root.handlers = [handler]


_configure_logging()

logger = logging.getLogger("service")
access_logger = logging.getLogger("service.access")

# ---------------------------------------------------------------------------
# Shared application state
# ---------------------------------------------------------------------------


@dataclass
class _AppState:
    recommender: Optional[HybridRecommender] = None
    ready: bool = False


_state = _AppState()

# ---------------------------------------------------------------------------
# Lifespan: load data + train model before the server accepts requests
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ARG001
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    logger.info("Loading data from %s", data_dir)

    interactions, apps, users = load_data(data_dir)
    rec = HybridRecommender()
    rec.fit(interactions, apps_df=apps, users_df=users)

    _state.recommender = rec
    _state.ready = True
    logger.info("Service is ready to serve requests.")
    yield
    # Teardown (nothing to release here)


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(title="MobUpps Recommender Service", version="1.0.0", lifespan=lifespan)

# ---------------------------------------------------------------------------
# Request logging middleware
# ---------------------------------------------------------------------------


@app.middleware("http")
async def _log_requests(request: Request, call_next) -> Response:
    t0 = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - t0) * 1000, 2)

    access_logger.info(
        "request",
        extra={
            "method": request.method,
            "path": request.url.path,
            "query": str(request.url.query),
            "status_code": response.status_code,
            "duration_ms": duration_ms,
        },
    )
    return response


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health() -> JSONResponse:
    """Liveness / readiness probe."""
    status = "ok" if _state.ready else "loading"
    return JSONResponse({"status": status})


@app.get("/recommend")
def recommend(
    user_id: str = Query(..., min_length=1, description="User identifier"),
    n: int = Query(
        ...,
        ge=1,
        le=100,
        description="Number of recommendations to return (1–100)",
    ),
) -> JSONResponse:
    """Return the top-n recommended app_ids for a given user.

    Unknown user_ids are handled gracefully via popularity fallback.
    """
    if not _state.ready or _state.recommender is None:
        return JSONResponse(
            {"detail": "Service is still initializing. Please retry shortly."},
            status_code=503,
        )

    recommendations = _state.recommender.recommend(user_id, n)
    return JSONResponse({"user_id": user_id, "recommendations": recommendations})


# ---------------------------------------------------------------------------
# Local dev entrypoint (Docker uses the uvicorn CLI in CMD)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("src.service:app", host="0.0.0.0", port=port, reload=False)
