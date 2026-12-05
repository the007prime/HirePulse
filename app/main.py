from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.tools.scraper import shutdown_browser_worker
from app.api.routes import api_router
from app.config import CORS_ORIGINS
from app.memory.stm import close_pool, init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield
    shutdown_browser_worker()
    close_pool()


def create_app() -> FastAPI:
    """Initialize and configure the FastAPI application."""
    app = FastAPI(
        title="HirePulse API - AI Job Hunter & Career Agent",
        description="Backend API for resume analysis, career coaching, job search, and memory-backed agentic chat.",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router, prefix="/api")
    return app


app = create_app()
