"""Vector database helper: turns the wine dataset into embeddings and loads them into Qdrant.

This replaces Azure OpenAI embeddings + Azure Cognitive Search from the original app with
Sentence Transformers (local embeddings) + Qdrant (local vector database).
"""

from __future__ import annotations

import logging
import os
import time
import warnings
from pathlib import Path

import pandas as pd
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# Qdrant's embedded "local mode" warns past 20,000 points. It handles this dataset fine;
# set QDRANT_URL to a Qdrant server (e.g. the Docker image) for anything bigger.
warnings.filterwarnings("ignore", message="Local mode is not recommended")

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = Path(os.getenv("DATA_PATH", ROOT / "wine-ratings.csv"))
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "wines")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
# Where Qdrant lives: a server URL (e.g. http://localhost:6333), a folder for on-disk
# local mode, or ":memory:" (the default) to rebuild the index on every start.
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_PATH = os.getenv("QDRANT_PATH", ":memory:")
# Optional cap on how many wines get indexed (handy on small machines). 0 = all of them.
MAX_DOCUMENTS = int(os.getenv("MAX_DOCUMENTS", "0"))


def load_wines(path: Path = DATA_PATH, limit: int = MAX_DOCUMENTS) -> list[dict]:
    """Read the wine ratings CSV as a list of dictionaries, ready for Qdrant payloads."""
    df = pd.read_csv(path, index_col=0)
    df = df.drop(columns=["grape"], errors="ignore")  # the column is empty in this dataset
    df = df.dropna(subset=["name", "notes"])
    df = df.fillna({"region": "Unknown region", "variety": "Wine"})
    if limit:
        df = df.head(limit)
    return df.to_dict("records")


def wine_to_text(wine: dict) -> str:
    """The text that gets embedded (and handed to the LLM as context) for one wine."""
    return (
        f"{wine['name']} — {wine['variety']} from {wine['region']}, "
        f"rated {wine['rating']:g}/100. {wine['notes']}"
    )


def get_qdrant_client() -> QdrantClient:
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL, api_key=os.getenv("QDRANT_API_KEY"))
    return QdrantClient(QDRANT_PATH) if QDRANT_PATH == ":memory:" else QdrantClient(path=QDRANT_PATH)


def create_vector_db(
    encoder: SentenceTransformer | None = None,
    client: QdrantClient | None = None,
    wines: list[dict] | None = None,
    batch_size: int = 1024,
) -> tuple[QdrantClient, SentenceTransformer]:
    """Produce embeddings for every wine and load them into Qdrant.

    Called once when the web application starts. If the collection already holds every
    wine (a persistent QDRANT_PATH or QDRANT_URL), the embeddings are reused instead of
    being computed again.
    """
    encoder = encoder or SentenceTransformer(EMBEDDING_MODEL)
    client = client or get_qdrant_client()
    wines = wines if wines is not None else load_wines()

    if client.collection_exists(COLLECTION_NAME):
        existing = client.count(COLLECTION_NAME, exact=True).count
        if existing == len(wines):
            logger.info("Collection '%s' already has %d wines; reusing it.", COLLECTION_NAME, existing)
            return client, encoder
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=encoder.get_sentence_embedding_dimension(),  # 384 for all-MiniLM-L6-v2
            distance=models.Distance.COSINE,
        ),
    )

    started = time.perf_counter()
    for start in range(0, len(wines), batch_size):
        batch = wines[start : start + batch_size]
        vectors = encoder.encode([wine_to_text(w) for w in batch], batch_size=64)
        client.upload_points(
            collection_name=COLLECTION_NAME,
            points=[
                models.PointStruct(id=start + i, vector=vector.tolist(), payload=wine)
                for i, (wine, vector) in enumerate(zip(batch, vectors))
            ],
            wait=True,
        )
        done = start + len(batch)
        logger.info("Embedded %d/%d wines (%.0fs elapsed)", done, len(wines), time.perf_counter() - started)
    logger.info(
        "Embedded and loaded %d wines into Qdrant in %.1fs.", len(wines), time.perf_counter() - started
    )
    return client, encoder


def search(
    client: QdrantClient, encoder: SentenceTransformer, query: str, limit: int = 3
) -> list[dict]:
    """Return the `limit` wines closest to the query, each with its similarity score."""
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=encoder.encode(query).tolist(),
        limit=limit,
    ).points
    return [{**hit.payload, "score": round(hit.score, 3)} for hit in hits]
