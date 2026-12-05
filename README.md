# DTU RAG

An AI tutor for DTU courses. Students practise problems and ask questions, and every answer is grounded in the course's own material, with links to the right page of the book. The interface and the course material are in Danish; the interface can also be switched to English.

The backend started from NTNU's `rag_app` and has since been extended substantially.

At DTU it runs with MAT1a, MAT1b, DynSys and InterMat. The course books are copyrighted and not included here; see [Adding a course](#adding-a-course) to add your own material.

## How it works

When a student asks something, the `rag` service retrieves the most relevant chunks from Qdrant (embedding search plus BM25 keyword hits), lets a small model rerank them and passes them to the chat model, which answers from them and cites its sources. Citations are turned into links that open the PDF at the cited passage.

Everything runs in Docker:

| Service | Role |
|---|---|
| `frontend` | nginx serving the static page and proxying API calls |
| `rag` | Flask API: retrieval, prompts and LLM calls |
| `qdrant` | Vector database |
| `ingest` | Chunks, embeds and uploads the course material; only started on demand |

## Requirements

- Docker Desktop (Windows or macOS), running
- About 15 GB of free disk space; the `ingest` image is about 10 GB
- An OpenAI API key (or another OpenAI-compatible endpoint)
- Python 3.11+, only for the test scripts in `scripts/`

## Getting started

The commands work in a macOS terminal and in PowerShell or Git Bash on Windows.

**1. Clone and create `.env`**

```bash
git clone git@gitlab.com:jonasamtoft/dtu-rag.git
cd dtu-rag/ext/rag_app
cp .env.example .env
```

Set your key in `LLM_API_KEY`. Never commit `.env`.

**2. Start the stack**

```bash
docker compose up -d --build
```

The page is now at http://localhost:8080, but there are no courses yet: add material to `notes/` (see [Adding a course](#adding-a-course)) and build the vector database once.

**3. Build the vector database**

```bash
docker compose run --rm ingest python -m ingest.ingest
docker compose restart rag
```

The first run builds the `ingest` image, which takes a while. The ingest itself takes a few minutes and costs well under 1 USD in embeddings for a few books; it ends by printing the total number of chunks.

**4. Check that it works**

Open http://localhost:8080, choose a course and work through a problem. Clicking a book link in an answer should open the book at the cited passage.

## Everyday use

| Task | Command (from `ext/rag_app`) |
|---|---|
| Start | `docker compose up -d` |
| Stop | `docker compose down` |
| Logs | `docker compose logs -f rag` |
| Backend changed (`.py`) | `docker compose up -d --build rag` |
| Frontend changed (`ops/www`) | Reload the page |
| `.env` changed | `docker compose up -d rag` |
| Course material changed | Run both commands from step 3 |

Ingest only re-embeds files that changed. Changing the embedding model rebuilds the whole database.

## Repository layout

| Path | Contents |
|---|---|
| `ext/rag_app/app.py` | API endpoints and prompts |
| `ext/rag_app/rag/` | Retrieval, reranking and LLM calls |
| `ext/rag_app/citations.py` | Links from answers to book pages |
| `ext/rag_app/ingest/` | Chunking, embedding, upload to Qdrant, and the ingest web UI (port 8001) |
| `ext/rag_app/ops/www/` | Frontend: plain HTML/CSS/JS, no build step |
| `ext/rag_app/ops/nginx/local.conf` | Routing for the local setup |
| `notes/` | Course material, one folder per course |
| `scripts/` | OCR and evaluation scripts |
| `eval/` | Evaluation cases (written for the DTU courses) |

## Adding a course

1. Put the material in `notes/<course>/` as a `.md` file with the same name as its `.pdf`. The folder name becomes the course name.
2. Run both commands from step 3.

A scanned PDF is first OCR'd with `scripts/ocr_pdf.py` and cleaned with `scripts/clean_ocr.py`. The OCR script needs access to an OCR server configured through the `OCR_*` values in `.env`. A PDF without a `.md` is converted with `marker` instead, which downloads several GB of models.

## Evaluation

Run the scripts from the repository root while the stack is up. On macOS use `python3`.

```bash
python scripts/run_questions.py --ids E7,K6
python scripts/run_exercises.py --ids O05,T01
```

| Script | Tests |
|---|---|
| `run_questions.py` | Answers, cited pages and coverage for `eval/questions*.csv` |
| `run_exercises.py` | Problem generation, hints and assessment for `eval/exercises*.csv` |
| `run_offtopic.py` | Refusal of off-topic requests and prompt injection (`eval/offtopic.csv`) |
| `run_retrieval.py` | Rank of the expected pages for dense, BM25 and hybrid search |

Most scripts call the paid API, so use `--ids` for small runs. Results are written to `eval/results/`, which is not tracked.

## Contributing

Create a branch for each change and merge it into `main` through a merge request.

## Troubleshooting

| Problem | Fix |
|---|---|
| The course list is empty | Run step 3 |
| Errors about missing variables | Check that `.env` is in `ext/rag_app` and filled in |
| `port is already allocated` | Another process is using 8080, 8000 or 6333 |
| Answers fail with 401 or 429 | The key is invalid or the account has no credit |
| A code change has no effect | Rebuild `rag`, see Everyday use |
