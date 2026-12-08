FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch keeps the image small (no CUDA libraries).
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt \
 && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY wine-ratings.csv .
COPY webapp/ webapp/

# Point at the llamafile running on the host, e.g.
#   docker run -p 8000:8000 -e OPENAI_BASE_URL=http://host.docker.internal:8080/v1 local-rag-api
EXPOSE 8000
CMD ["uvicorn", "webapp.main:app", "--host", "0.0.0.0", "--port", "8000"]
