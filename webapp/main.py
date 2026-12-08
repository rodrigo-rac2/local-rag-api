"""RAG HTTP API: FastAPI + Qdrant + Sentence Transformers + a local Llamafile LLM.

POST /ask with a question about wine. The app finds the closest wines in Qdrant and asks
the LLM (Phi-2 served by Llamafile through its OpenAI-compatible API) to answer from them.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from openai import APIConnectionError, OpenAI
from pydantic import BaseModel, Field

load_dotenv()  # read .env before the helper module picks up its settings

from webapp import vectordb  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s:     %(message)s")

# Llamafile exposes an OpenAI-compatible API, so the regular OpenAI client works unchanged.
# Defaults match a llamafile started locally on port 8080 (see .env.example).
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1")
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "sk-no-key-required")
LLM_MODEL = os.getenv("LLM_MODEL", "LLaMA_CPP")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "250"))

INSTRUCTIONS = (
    "You are a sommelier who helps people find the best wine for their taste. "
    "Recommend wines using ONLY the wines listed in the context. Name the wine, "
    "say why it matches the request, and mention its rating. Keep the answer short."
)

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the embeddings and load them into Qdrant before the API accepts requests.
    state["qdrant"], state["encoder"] = vectordb.create_vector_db()
    state["llm"] = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    yield
    state.clear()


app = FastAPI(
    title="Wine RAG API",
    description="Retrieval Augmented Generation with Qdrant, Sentence Transformers and Llamafile.",
    lifespan=lifespan,
)


class Body(BaseModel):
    query: str = Field(..., min_length=1, examples=["Suggest a bold red wine from Napa Valley"])
    limit: int = Field(3, ge=1, le=10, description="How many wines to retrieve as context")


class Source(BaseModel):
    name: str
    variety: str
    region: str
    rating: float
    score: float


class Answer(BaseModel):
    response: str
    sources: list[Source]


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs", status_code=301)


@app.get("/health")
def health():
    """Liveness check that also reports how many wines are in the vector database."""
    count = state["qdrant"].count(vectordb.COLLECTION_NAME, exact=True).count
    return {"status": "ok", "collection": vectordb.COLLECTION_NAME, "documents": count}


@app.post("/ask", response_model=Answer)
def ask(body: Body):
    """
    Retrieve the wines that best match the query from Qdrant and let the local LLM
    (Llamafile) write a recommendation grounded in them.
    """
    sources = search(body.query, body.limit)
    try:
        response = assistant(body.query, sources)
    except APIConnectionError:
        raise HTTPException(
            status_code=503,
            detail=f"Cannot reach the LLM at {LLM_BASE_URL}. Is the llamafile running?",
        )
    return {"response": response, "sources": sources}


def search(query: str, limit: int = 3) -> list[dict]:
    """Semantic search in Qdrant; returns the closest wines with their similarity scores."""
    return vectordb.search(state["qdrant"], state["encoder"], query, limit=limit)


def assistant(query: str, sources: list[dict]) -> str:
    context = "\n".join(f"- {vectordb.wine_to_text(w)}" for w in sources)
    completion = state["llm"].chat.completions.create(
        model=LLM_MODEL,
        # Instructions, context and question go in a single user message: Phi-2 is not
        # chat-tuned and tends to echo or ignore a separate system message.
        messages=[
            {
                "role": "user",
                "content": f"{INSTRUCTIONS}\n\nContext:\n{context}\n\nQuestion: {query}\nAnswer:",
            }
        ],
        temperature=0.2,
        max_tokens=LLM_MAX_TOKENS,
    )
    answer = (completion.choices[0].message.content or "").strip()
    return answer.removeprefix("Answer:").strip()
