import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import EMBEDDING_DIM, EMBEDDING_MODEL, GEMINI_API


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Return shared Google Generative AI embeddings instance configured with output_dimensionality."""
    api_key = GEMINI_API or os.getenv("GEMINI_API") or os.getenv("GOOGLE_API_KEY") or "unset-api-key"
    kwargs = {
        "model": EMBEDDING_MODEL,
        "google_api_key": api_key,
    }
    if EMBEDDING_DIM and EMBEDDING_DIM > 0:
        kwargs["output_dimensionality"] = EMBEDDING_DIM
    try:
        return GoogleGenerativeAIEmbeddings(**kwargs)
    except TypeError:
        kwargs.pop("output_dimensionality", None)
        return GoogleGenerativeAIEmbeddings(**kwargs)


# Shared singleton instance
embeddings = get_embeddings()
