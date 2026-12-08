# local-rag-api

[![Tests and end-to-end /ask](https://github.com/rodrigo-rac2/local-rag-api/actions/workflows/e2e.yml/badge.svg)](https://github.com/rodrigo-rac2/local-rag-api/actions/workflows/e2e.yml)

A **Retrieval Augmented Generation (RAG) HTTP API** that runs entirely on your own machine.
Ask it for a wine recommendation and it searches 32,780 rated wines by meaning, then has a
local LLM write an answer grounded in the wines it found.

It started as [alfredodeza/azure-rag](https://github.com/alfredodeza/azure-rag), a FastAPI app
built on Azure OpenAI and Azure Cognitive Search. This version replaces every cloud component
with open-source pieces that run locally, so there are no API keys, no cloud bills and no data
leaving the machine.

| Concern | Original (Azure) | This project (local) |
|---|---|---|
| Embeddings | Azure OpenAI embeddings deployment | [Sentence Transformers](https://www.sbert.net/) `all-MiniLM-L6-v2` |
| Vector database | Azure Cognitive Search | [Qdrant](https://qdrant.tech/) (embedded, on disk, or a server) |
| LLM | Azure OpenAI chat deployment | [Phi-2](https://huggingface.co/microsoft/phi-2) served by [Llamafile](https://github.com/Mozilla-Ocho/llamafile) |
| LLM client | `openai` 0.28 with `api_type="azure"` | `openai` 1.x pointed at Llamafile's OpenAI-compatible API |
| Loading the index | Separate notebook, run by hand | Automatic when the web app starts |
| Framework glue | LangChain | Plain Python: `qdrant-client` and `sentence-transformers` |

Built as the *Create a RAG HTTP API* lab of Duke University's
[Large Language Model Operations (LLMOps) Specialization](https://www.coursera.org/specializations/large-language-model-operations) on Coursera.

## How it works

```mermaid
flowchart LR
    subgraph startup["On startup (once)"]
        CSV[wine-ratings.csv<br/>32,780 wines] --> ST1[Sentence Transformers<br/>all-MiniLM-L6-v2]
        ST1 -->|384-dim vectors + payload| Q[(Qdrant)]
    end
    subgraph request["POST /ask"]
        U[Question] --> ST2[Embed question]
        ST2 -->|cosine search, top 3| Q
        Q -->|matching wines| P[Prompt = instructions<br/>+ wines + question]
        P --> L[Phi-2 via Llamafile<br/>OpenAI-compatible API]
        L --> A[Answer + sources]
    end
```

1. **Startup.** FastAPI's `lifespan` hook calls `create_vector_db()` in
   [`webapp/vectordb.py`](webapp/vectordb.py). It reads the CSV into a list of dictionaries,
   embeds each wine (name, variety, region, rating and tasting notes) and uploads the vectors to
   Qdrant with the wine as the payload. The index is saved in `qdrant_storage/`, so later
   starts reuse it instead of embedding everything again.
2. **Retrieval.** `/ask` embeds the question with the same model and asks Qdrant for the closest
   wines by cosine similarity.
3. **Generation.** The retrieved wines go into the prompt as context, and the regular OpenAI
   Python client sends it to the local Llamafile. The API returns the answer together with the
   wines it was based on, so every recommendation can be checked against its sources.

## Quick start

You need Python 3.10+ and a machine with a reasonably fast CPU and at least 8 GB of RAM.
No GPU is required.

### 1. Install the dependencies

```bash
git clone https://github.com/rodrigo-rac2/local-rag-api.git
cd local-rag-api
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Linux without a GPU, `pip install torch --index-url https://download.pytorch.org/whl/cpu`
first avoids downloading the CUDA libraries.

### 2. Start the LLM (Phi-2 llamafile)

A llamafile is a single executable that bundles the model weights and a llama.cpp server with an
OpenAI-compatible API. The helper script downloads Phi-2 once (about 1.7 GB) and serves it on
`http://127.0.0.1:8080`:

```bash
./scripts/start_llamafile.sh
```

Leave it running and use a second terminal for the next steps. On Windows, download
[`phi-2.Q4_K_M.llamafile`](https://huggingface.co/jartine/phi-2-llamafile/resolve/main/phi-2.Q4_K_M.llamafile),
rename it to end in `.exe` and run it with `--server --nobrowser`.

### 3. Point the app at the llamafile

```bash
cp .env.example .env
```

The defaults already target the local llamafile instead of Azure:

```dotenv
OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
OPENAI_API_KEY="sk-no-key-required"
LLM_MODEL="LLaMA_CPP"
```

### 4. Start the web app

```bash
uvicorn webapp.main:app --reload
```

The first start embeds all 32,780 wines and loads them into Qdrant, which takes several minutes
on a laptop CPU (progress is logged). Set `MAX_DOCUMENTS=2000` in `.env` for a start in seconds.
Restarts reuse the saved index and are ready almost immediately.

### 5. Ask a question

Open **http://127.0.0.1:8000/docs**, expand `POST /ask`, click *Try it out* and send:

```json
{ "query": "Suggest me an amazing Malbec wine from Argentina" }
```

Or from the command line:

```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Suggest me an amazing Malbec wine from Argentina"}'
```

## Example responses

These are real responses from Phi-2, copied from the end-to-end CI run.

**"Suggest me an amazing Malbec wine from Argentina"**

```json
{
    "response": "Fabre Montmayou Gran Reserva Malbec 2013 from Mendoza, Argentina is an amazing Malbec wine from Argentina. It has a very intense and beautiful bouquet with plenty of wild blackberries, licorice, and spices. On the palate, the wine shows a remarkable balance with very elegant, delicate and silky tannins. It is rated 92/100.",
    "sources": [
        {
            "name": "Fabre Montmayou Gran Reserva Malbec 2013",
            "variety": "Red Wine",
            "region": "Mendoza, Argentina",
            "rating": 92.0,
            "score": 0.799
        },
        {
            "name": "Fabre Montmayou Gran Reserva Malbec 2011",
            "variety": "Red Wine",
            "region": "Argentina",
            "rating": 91.0,
            "score": 0.794
        },
        {
            "name": "Argento Malbec 2015",
            "variety": "Red Wine",
            "region": "Argentina",
            "rating": 89.0,
            "score": 0.794
        }
    ]
}
```

**"I want a crisp white wine to pair with oysters"**

> I recommend the Cullen Kevin John Chardonnay 2012. It is a crisp white wine from Margaret River,
> Western Australia, Australia, rated 94/100. It has intense and complex flavors of citrus,
> almond, pear and green apple, which are perfect for pairing with oysters. [...]

Top source: Cullen Kevin John Chardonnay 2012 (White Wine, Margaret River, 94).

**"Which champagne would you open for a celebration?"**

> I would recommend the Dom Perignon Vintage with Gift Box 2006. It has a rating of 95/100 and
> has bold, full bodied and assertive flavors that linger on the finish. It is perfect for a
> celebration.

Sources: three Champagnes; the model picked the highest rated of them (Dom Perignon 2006, 95)
rather than the closest match.

On the GitHub Actions runner (2 vCPUs), the first start embedded all 32,780 wines in about
14 minutes, and a restart reusing the saved index was ready in 9 seconds. Each answer took
40 to 60 seconds from Phi-2 on that CPU.

Small local models make mistakes, so the `sources` field is there to check the answer against
what was actually retrieved.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/ask` | Body `{"query": "...", "limit": 3}`. Returns `{"response": "...", "sources": [...]}`. `limit` (1–10) sets how many wines are retrieved as context. |
| `GET` | `/health` | Status and the number of wines in the vector database. |
| `GET` | `/docs` | Interactive Swagger UI. `/` redirects here. |

`/ask` returns `422` for an empty query and `503` with a clear message when the llamafile is not
running.

## Configuration

All settings are environment variables, read from `.env` (see [`.env.example`](.env.example)).

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_BASE_URL` | `http://127.0.0.1:8080/v1` | Any OpenAI-compatible endpoint: Llamafile, OpenAI, Ollama… |
| `OPENAI_API_KEY` | `sk-no-key-required` | Llamafile ignores it; set a real key for OpenAI. |
| `LLM_MODEL` | `LLaMA_CPP` | Model name sent to the endpoint. |
| `LLM_MAX_TOKENS` | `250` | Maximum answer length. |
| `QDRANT_PATH` | `qdrant_storage` in `.env.example` (`:memory:` if unset) | Folder for the embedded Qdrant index, or `:memory:` to rebuild on every start. |
| `QDRANT_URL` | unset | Use a Qdrant server instead, e.g. `docker run -p 6333:6333 qdrant/qdrant` and `http://localhost:6333`. |
| `QDRANT_COLLECTION` | `wines` | Collection name. |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Any Sentence Transformers model. |
| `MAX_DOCUMENTS` | `0` (all) | Index only the first N wines for a faster start. |
| `DATA_PATH` | `wine-ratings.csv` | The dataset to index. |

## Testing

```bash
pip install -r requirements-dev.txt
pytest -v
```

The unit tests swap in a small hashing encoder for Sentence Transformers and a stub for the LLM,
so they run in seconds without downloading any model. They cover loading the data, building the
Qdrant collection at startup, reusing an existing collection, the `/ask` contract and input
validation.

The [end-to-end workflow](.github/workflows/e2e.yml) runs the real stack on every push: it
downloads the Phi-2 llamafile, starts it, starts the web app (which embeds every wine into
Qdrant), checks that `/docs` loads, calls `/ask` with three questions, then restarts the app to
confirm it reuses the saved index. The responses appear in each run's summary.

## Docker

```bash
docker build -t local-rag-api .
docker run -p 8000:8000 -e OPENAI_BASE_URL=http://host.docker.internal:8080/v1 local-rag-api
```

The image bakes in the embedding model; run the llamafile on the host as in step 2.
On Linux, add `--add-host=host.docker.internal:host-gateway`.

## Project structure

```
.
├── webapp/
│   ├── main.py             # FastAPI app: startup hook, /ask, /health, LLM call
│   └── vectordb.py         # Helper: load CSV, embed, load into Qdrant, search
├── scripts/
│   └── start_llamafile.sh  # Download and serve the Phi-2 llamafile
├── tests/test_app.py       # Fast tests, no model downloads
├── wine-ratings.csv        # 32,780 wines with ratings and tasting notes
├── .env.example            # Local llamafile + Qdrant settings
├── Dockerfile
└── .github/workflows/e2e.yml
```

## Design notes

- **Index at startup, persisted.** The lab asks for a helper that builds the embeddings when the
  app starts. Keeping the index on disk means that cost is paid once: on startup the helper
  compares the collection's point count with the dataset and only re-embeds when they differ.
- **One prompt message for Phi-2.** Phi-2 is a base model, not chat-tuned, and tends to echo or
  ignore a separate system message. Instructions, retrieved wines and the question go into a
  single user message, and a leading `Answer:` echo is stripped.
- **Top 3 wines as context instead of 1.** The original app passed only the single best match.
  Three gives the model room to compare and keeps the prompt short enough for a CPU.
- **Sources in the response.** Returning what was retrieved makes the API easy to debug and lets
  clients show why a wine was suggested.
- **Dependency versions.** The course's pinned versions (`qdrant-client==1.9.0`,
  `sentence-transformers==2.2.2`, `openai==1.11.1`) no longer install cleanly on current Python,
  so `requirements.txt` sets minimum versions instead.

## Credits

- Original application and `wine-ratings.csv`: [alfredodeza/azure-rag](https://github.com/alfredodeza/azure-rag)
  by Alfredo Deza (MIT).
- Qdrant and Sentence Transformers usage follows the course's
  [learn-retrieval-augmented-generation](https://github.com/alfredodeza/learn-retrieval-augmented-generation) examples.
- [Llamafile](https://github.com/Mozilla-Ocho/llamafile) by Mozilla; Phi-2 by Microsoft.

## License

[MIT](LICENSE)
