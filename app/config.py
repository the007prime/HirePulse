import logging
import os
import hashlib
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Environment
APP_ENV = os.getenv("APP_ENV", os.getenv("ENV", "development")).lower()

# Authentication / JWT
_DEFAULT_DEV_JWT_SECRET = "hirepulse-dev-secret-key-change-me-in-production-32bytes"
_raw_jwt_secret = os.getenv("JWT_SECRET_KEY", "")
if not _raw_jwt_secret:
    if APP_ENV == "production":
        raise RuntimeError("JWT_SECRET_KEY must be set (>= 32 bytes) in production.")
    logger.warning("JWT_SECRET_KEY is not set; using development fallback secret.")
    JWT_SECRET_KEY = _DEFAULT_DEV_JWT_SECRET
elif len(_raw_jwt_secret.encode("utf-8")) < 32:
    if APP_ENV == "production":
        raise RuntimeError("JWT_SECRET_KEY must be at least 32 bytes in production.")
    logger.warning(
        "JWT_SECRET_KEY is shorter than 32 bytes; deriving a 32-byte key for development."
    )
    JWT_SECRET_KEY = hashlib.sha256(_raw_jwt_secret.encode("utf-8")).hexdigest()
else:
    JWT_SECRET_KEY = _raw_jwt_secret

JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 60 * 24

# PostgreSQL Configuration
POSTGRES_USER = os.getenv("POSTGRES_USER", "postgres")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "postgres")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "hirepulse")

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    DATABASE_URL = f"postgresql://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"

# MinIO Object Storage Configuration
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "hirepulse-uploads")
MINIO_SECURE = os.getenv("MINIO_SECURE", "false").lower() in ("true", "1", "yes")

# File constraints
ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".csv",
    ".md",
    ".markdown",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".rst",
    ".html",
    ".htm",
    ".py",
    ".log",
}
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB

# API Keys & Endpoints
OPENR_API = os.getenv("OPENR_API")
GROQ_API = os.getenv("GROQ_API") or os.getenv("GROQ_API_KEY")
GEMINI_API = os.getenv("GEMINI_API") or os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
JINA_API_KEY = os.getenv("JINA_API_KEY")
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")

# Web Scraping Configuration
SCRAPE_TIMEOUT_SECONDS = float(os.getenv("SCRAPE_TIMEOUT_SECONDS", "12.0"))
SCRAPE_MAX_CHARS = int(os.getenv("SCRAPE_MAX_CHARS", "6000"))
SCRAPE_MAX_PAGES = int(os.getenv("SCRAPE_MAX_PAGES", "3"))
SCRAPE_MIN_CONTENT_CHARS = int(os.getenv("SCRAPE_MIN_CONTENT_CHARS", "250"))

# Langfuse Configuration
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
if LANGFUSE_PUBLIC_KEY:
    os.environ["LANGFUSE_PUBLIC_KEY"] = LANGFUSE_PUBLIC_KEY
if LANGFUSE_SECRET_KEY:
    os.environ["LANGFUSE_SECRET_KEY"] = LANGFUSE_SECRET_KEY
if LANGFUSE_HOST:
    os.environ["LANGFUSE_HOST"] = LANGFUSE_HOST
    os.environ["LANGFUSE_BASE_URL"] = LANGFUSE_HOST

# LLM Provider & Model Resolution (avoid pairing a key with the wrong base URL)
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

_requested_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
if _requested_provider == "groq":
    if GROQ_API:
        LLM_PROVIDER = "groq"
        LLM_API_KEY = GROQ_API
        LLM_BASE_URL = GROQ_BASE_URL
    elif OPENR_API:
        logger.warning("LLM_PROVIDER=groq requested but GROQ_API is unset; falling back to OpenRouter.")
        LLM_PROVIDER = "openrouter"
        LLM_API_KEY = OPENR_API
        LLM_BASE_URL = OPENROUTER_BASE_URL
    else:
        LLM_PROVIDER = "groq"
        LLM_API_KEY = None
        LLM_BASE_URL = GROQ_BASE_URL
elif _requested_provider == "openrouter":
    if OPENR_API:
        LLM_PROVIDER = "openrouter"
        LLM_API_KEY = OPENR_API
        LLM_BASE_URL = OPENROUTER_BASE_URL
    elif GROQ_API:
        logger.warning("LLM_PROVIDER=openrouter requested but OPENR_API is unset; falling back to Groq.")
        LLM_PROVIDER = "groq"
        LLM_API_KEY = GROQ_API
        LLM_BASE_URL = GROQ_BASE_URL
    else:
        LLM_PROVIDER = "openrouter"
        LLM_API_KEY = None
        LLM_BASE_URL = OPENROUTER_BASE_URL
else:
    if GROQ_API:
        LLM_PROVIDER = "groq"
        LLM_API_KEY = GROQ_API
        LLM_BASE_URL = GROQ_BASE_URL
    else:
        LLM_PROVIDER = "openrouter"
        LLM_API_KEY = OPENR_API
        LLM_BASE_URL = OPENROUTER_BASE_URL

_default_primary = "openai/gpt-oss-120b" if LLM_PROVIDER == "groq" else "baidu/ernie-5.5-flash-preview:free"
_default_fast = "qwen/qwen3.8-27b" if LLM_PROVIDER == "groq" else "meta-llama/llama-3.1-8b-instruct"
_default_secondary_fallback = "openai/gpt-oss-20b" if LLM_PROVIDER == "groq" else "meta-llama/llama-3.1-8b-instruct"

MODEL_NAME = os.getenv("MODEL_NAME") or _default_primary
FALLBACK_MODEL_NAME = os.getenv("FALLBACK_MODEL_NAME") or _default_fast
SECONDARY_FALLBACK_MODEL_NAME = os.getenv("SECONDARY_FALLBACK_MODEL_NAME") or _default_secondary_fallback
ROUTER_MODEL = os.getenv("ROUTER_MODEL") or _default_fast
SUMMARY_MODEL = os.getenv("SUMMARY_MODEL") or _default_fast
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low").strip().lower()

# Embeddings & RAG
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-2")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "768"))
SMALL_DOC_CHAR_LIMIT = int(os.getenv("SMALL_DOC_CHAR_LIMIT", "10000"))

# CORS Origins
CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

# Scope routing, review policy & external readers
DECIDER_MODEL = os.getenv("DECIDER_MODEL") or "perplexity/pplx-decider-flash-v1.3:free"
ENABLE_SYNC_OUTPUT_REVIEW = os.getenv("ENABLE_SYNC_OUTPUT_REVIEW", "false").lower() in {"true", "1", "yes"}
ENABLE_JINA_FALLBACK = os.getenv("ENABLE_JINA_FALLBACK", "true").lower() in {"true", "1", "yes"}
GITHUB_READ_TOKEN = os.getenv("GITHUB_READ_TOKEN")

# LinkedIn / Job Search MCP Configuration
JSEARCH_API_KEY = os.getenv("JSEARCH_API_KEY")
JSEARCH_RAPIDAPI_KEY = os.getenv("JSEARCH_RAPIDAPI_KEY")
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY")
LINKEDIN_MCP_TRANSPORT = os.getenv("LINKEDIN_MCP_TRANSPORT", "streamable-http").strip().lower()
LINKEDIN_MCP_HOST = os.getenv("LINKEDIN_MCP_HOST", "127.0.0.1").strip()
LINKEDIN_MCP_PORT = int(os.getenv("LINKEDIN_MCP_PORT", "8001"))
LINKEDIN_MCP_URL = os.getenv("LINKEDIN_MCP_URL", f"http://{LINKEDIN_MCP_HOST}:{LINKEDIN_MCP_PORT}/mcp")
LINKEDIN_MCP_AUTH_TOKEN = os.getenv("LINKEDIN_MCP_AUTH_TOKEN")
JOB_CACHE_TTL_SECONDS = int(os.getenv("JOB_CACHE_TTL_SECONDS", "900"))
