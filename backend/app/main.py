"""Siglum API."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import router
from .config.settings import get_settings
from .services import stores

settings = get_settings()
logging.basicConfig(level=settings.log_level)
log = logging.getLogger("siglum")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        stores.init_neo4j()
    except Exception as exc:  # a dead store must not stop the API booting
        log.warning("neo4j unavailable at startup: %s", exc)
    yield
    try:
        stores.neo4j().close()
    except Exception:
        pass


app = FastAPI(title="Siglum", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(router)


@app.get("/api/health")
def health() -> dict:
    s = get_settings()
    stores_health = stores.health()
    return {
        "ok": all(v.get("ok") for v in stores_health.values()),
        "vault": str(s.vault),
        "vault_exists": s.vault.is_dir(),
        "llm_provider": s.llm_provider,
        "llm_key_set": bool(s.groq_api_key or s.anthropic_api_key or s.openai_api_key),
        "stores": stores_health,
    }
