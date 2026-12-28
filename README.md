# Agentic Research Assistant

Agentic Research Assistant is one research workspace for LLM Q&A, PDF reading and summaries, hybrid retrieval, cited paper comparisons, and a LangGraph research agent. Every section keeps the conversation, so follow-up questions build on earlier answers.

**Live demo:** https://agentic-research-assistant-t1yl.onrender.com

## RAG workflow

```text
PDFs → FastAPI validation → PDFium text extraction
     → render/OCR only scan-like pages with local RapidOCR
     → LangChain page-aware text chunks → local ONNX embeddings (8-bit MiniLM, no PyTorch)
     → persistent Chroma database

Question → BM25 keyword candidates + Chroma vector candidates → Reciprocal Rank Fusion
         → local ONNX cross-encoder reranking → selected excerpts with filename/page
         → language model (Groq, falling back to Gemini) → answer with inline source citations
```

Selectable text and OCR are processed locally. RapidOCR uses ONNX Runtime on scanned/image-only pages and does not call a model API. The language model is used for answers and summaries only. Chroma data stays in `data/chroma/` by default. No Docling, Tesseract, or external OCR API is used.

## Configure

The project-root `.env` needs at least one language-model key. Both providers have free tiers and speak the OpenAI-compatible API; requests go to the first provider in `LLM_PROVIDERS` order and automatically retry on the next one if it times out, is rate-limited, or fails:

```text
GROQ_API_KEY=your Groq key            # https://console.groq.com/keys
GEMINI_API_KEY=your Gemini key        # https://aistudio.google.com/apikey
# LLM_PROVIDERS=groq,gemini           # order of preference
# GROQ_MODEL=openai/gpt-oss-120b
# GEMINI_MODEL=gemini-flash-lite-latest
# Optional; defaults to data/chroma under the project root.
# CHROMA_DB_DIR=data/chroma
```

Search uses two small local models run with ONNX Runtime through `fastembed`: 8-bit quantized `all-MiniLM-L6-v2` for embeddings and `ms-marco-MiniLM-L-6-v2` for reranking (about 25 MB together, well under 100 MB of RAM). They download once from Hugging Face into `.cache/models/` and then run offline, with no model API call or Hugging Face key. No PyTorch is required.

Keep `.env` private. It is excluded by `.gitignore`; `.env.example` is a safe template.

## Install and run on Windows PowerShell

Quick start: `.\start.ps1` builds the UI and serves everything at `http://127.0.0.1:8000`; `.\start.ps1 -Dev` runs FastAPI plus the Vite hot-reload server at `http://localhost:5173`. If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

To set up manually, run these commands from the project root (the directory containing `requirements.txt`):

```powershell
if (-not (Test-Path .venv)) { py -3.13 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

LangChain, Chroma, RapidOCR, and ONNX Runtime make up most of the install. RapidOCR's default models are bundled with its package; OCR inference does not require a model API key or OCR service.

Start FastAPI in terminal 1:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --reload-dir app
```

Start the React frontend in terminal 2 (requires Node.js 20+):

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The Vite dev server proxies `/api` and `/health` to FastAPI at `http://127.0.0.1:8000`; set `BACKEND_URL` in `frontend/.env.local` if the backend runs elsewhere.

To serve the UI from FastAPI instead (one process, no Node at runtime), build it once with `npm run build` inside `frontend/`. When `frontend/dist/` exists, FastAPI serves the app at `http://127.0.0.1:8000/`; otherwise `/` redirects to the API docs.

FastAPI documentation is at `http://127.0.0.1:8000/docs`. The reload watcher is limited to `app/` so changes under `.venv/` do not restart the backend and reload the embedding model. Restart FastAPI after changing `.env`.

## API routes

- `POST /api/v1/qa` — direct LLM question and answer (Stage 1).
- `POST /api/v1/documents/summarize` — extract/OCR a PDF locally, then summarize it (Stage 2).
- `POST /api/v1/rag/ingest` — multipart upload field `files`, one or more PDFs (maximum 10 per request, 25 MB each).
- `POST /api/v1/rag/search` — retrieve and inspect passages without calling the language model; accepts `retrieval_mode` (`hybrid`, `vector`, or `bm25`), `candidate_k`, and `rerank`.
- `POST /api/v1/rag/ask` — retrieve passages and ask the language model; accepts the same retrieval settings plus `top_k`.
- `GET /api/v1/research/papers` — list indexed papers and their page/chunk counts.
- `POST /api/v1/research/compare` — compare 2–10 selected papers with per-paper retrieval and page citations.
- `POST /api/v1/agent/run` — plan toward a research goal, call local-paper/web-search tools, and return a cited answer with a visible tool trace.
- `GET /health` — backend health check.

Each RAG chunk stores the PDF filename, page number, and character offset as metadata. Re-ingesting a file with the same filename replaces its old chunks and refreshes the cached BM25 index. Inline citations use `[filename, p. N]`; the UI also lists the passages, contributing retrieval ranks, and scores. Chroma distance is meaningful only for vector results; a lower distance is closer. BM25, RRF, and cross-encoder scores are ranking signals, not calibrated answer-confidence values.

## Stage 5: advanced hybrid retrieval

The RAG question form and paper comparison form can each select a retrieval strategy:

- **Vector:** Chroma finds passages with semantically similar meaning, including wording that differs from the question.
- **BM25:** a local keyword scorer rewards query terms that occur in a passage, with IDF and length normalization. Its inverted index is built from Chroma text and cached in memory; ingestion invalidates it, and it rebuilds from Chroma after a backend restart.
- **Hybrid:** retrieve candidates with both methods and combine their ranks with Reciprocal Rank Fusion (RRF). RRF avoids comparing raw BM25 scores directly with Chroma distances.
- **Cross-encoder reranking:** score each bounded candidate passage together with the user's question, then order by that relevance score. It runs locally and can be turned off to compare the fused order.

`candidate_k` limits how many candidates each enabled retriever sends to fusion/reranking; `top_k` controls how many final passages are returned. This candidate bound and cached BM25/cross-encoder models keep repeated retrievals faster and the local reranker workload predictable.

To try each feature without using a model request, open **Documents → Ask library**, enter a question, choose **Hybrid**, **Vector**, or **BM25**, then click **Preview evidence**. The UI shows each source passage and its vector rank/distance, BM25 rank/score, RRF score, and cross-encoder score where applicable. Use **Search and answer** to pass the selected passages to the language model afterward.

Example API request that previews hybrid retrieval and reranking without calling the language model:

```powershell
$body = @{
    question = "What attention mechanism does the paper propose?"
    top_k = 5
    candidate_k = 12
    retrieval_mode = "hybrid"
    rerank = $true
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/api/v1/rag/search" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

## Stage 4: compare papers

Open **Compare papers**, select at least two indexed PDFs, keep or edit the comparison request, then click **Compare selected papers**. The backend retrieves the requested number of excerpts separately from each paper, so one paper cannot crowd every other paper out of the context. The comparison covers methodology, algorithms/models, experiments and results, stated limitations, and evidence-based research gaps. It distinguishes author-stated gaps from analysis inferred from the excerpts. The answer includes inline page citations and an evidence list for checking them.

Example comparison request:

```text
Compare each paper's problem, model or algorithm, dataset, evaluation metric, and reported result. Which limitations do the authors state? What possible research gaps can be inferred from the differences? Cite every paper-specific claim.
```

PowerShell API example (replace the paper names with exact filenames returned by `GET /api/v1/research/papers`):

```powershell
$body = @{
    papers = @("Paper A.pdf", "Paper B.pdf")
    question = "Compare methods, algorithms, datasets, results, limitations, and research gaps. Cite the page for each claim."
    top_k_per_paper = 3
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/api/v1/research/compare" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

### Evidence checks and citation limits

Each successful tool result is assigned an ID such as [S1]. The final answer is asked to cite those IDs, and the backend checks that each used ID maps to a source returned during that run. Unmatched IDs or answers with no usable citations are flagged in the UI. This catches citation-format errors; it cannot prove that a model's interpretation of a cited passage is correct, so expand the source record to verify important claims. Web search returns snippets only, so treat those as leads rather than as proof of the full linked page.

## Stage 6: LangGraph research agent

Open **Agent** in the web UI and describe the outcome you want. The agent makes a short visible plan, then the language model chooses between the selected read-only tools:

- `search_local_papers` calls the existing Stage 5 BM25/vector/hybrid retrieval and optional local cross-encoder reranker. Results include the PDF filename and page number.
- `web_search` uses the separate `ddgs` package to search the public web and return titles, URLs, and snippets.
- After each result, LangGraph returns to the model. It can assess evidence, make another focused search, or write a final response. A user-selected tool-call limit bounds this loop.

The UI displays the plan, the final answer, source-ID mappings, a citation check, the tool trace, and whether the search limit was reached. The agent cites evidence with IDs such as [S1]; the UI maps each ID to its returned paper/page excerpt or web search snippet. Retrieved source text is treated as untrusted evidence. The configured model must support OpenAI-compatible `tools`/function calling; otherwise `/agent/run` returns a provider error. The app displays a concise plan and tool trace, not hidden chain-of-thought.

### Run and inspect the new features

1. Add relevant PDFs in **Documents → Add to library** if you want the local-paper tool to return evidence.
2. Start FastAPI and the React frontend using the two terminal commands in **Install and run on Windows PowerShell**.
3. Open **Agent** and paste your research request into the **Research goal** box.
4. Keep both source checkboxes enabled. In **Agent settings**, choose **Hybrid**, enable reranking, and set the tool-call limit to 6.
5. Click **Plan and research**. Inspect the plan, source map, citation check, and tool activity.

Example goal:

```text
Compare the original Transformer paper's attention mechanism with later work on efficient attention. Use my indexed papers for evidence, search the web for newer work, and identify tradeoffs and a well-supported research gap. Cite every important claim.
```

PowerShell API example (index local PDFs first if you want local evidence):

```powershell
$body = @{
    goal = "Compare attention mechanisms in my indexed papers and recent web sources. Explain tradeoffs and cite each claim."
    use_knowledge_base = $true
    use_web_search = $true
    max_tool_calls = 6
    top_k = 4
    retrieval_mode = "hybrid"
    rerank = $true
} | ConvertTo-Json

Invoke-RestMethod `
    -Uri "http://127.0.0.1:8000/api/v1/agent/run" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

Search terms go to DDGS public search providers, and local excerpts are sent to the language model as context. The agent can search and read only; it cannot edit files, upload documents, or perform other external actions.

## Code and file responsibilities

```text
Agentic Research Assistant/
├── frontend/                      # React (Vite) UI
│   ├── vite.config.js             # Dev server and /api proxy to FastAPI
│   └── src/
│       ├── App.jsx                # Sidebar navigation, theme, backend health, shared paper library
│       ├── api.js                 # Fetch wrapper and FastAPI error formatting
│       ├── hooks.js               # Request state (elapsed timer, cancel) and persisted state
│       ├── styles.css             # Design system, dark and light themes
│       ├── components/            # Markdown with citation chips, evidence, dropzone, settings, UI kit
│       └── pages/                 # Ask, Documents, Compare, and Agent workspaces
├── app/
│   ├── main.py                    # FastAPI app, routes, model warm-up, client config, static UI
│   ├── settings.py                # PUBLIC_DEMO and other deployment switches
│   ├── rate_limit.py              # Per-visitor request limit for the public demo
│   ├── visitor.py                 # Anonymous visitor IDs that keep public uploads private
│   ├── prompts/
│   │   ├── qa.py                  # Direct Q&A behavior prompt
│   │   ├── rag.py                 # Evidence-only answer and citation prompt
│   │   ├── research.py            # Comparison, limitations, and gap-analysis prompt
│   │   └── summarization.py       # Map/reduce summary prompts
│   ├── routes/
│   │   ├── agent.py               # Stage 6 goal-driven research-agent API
│   │   ├── qa.py                  # Stage 1 API endpoint
│   │   ├── documents.py           # Stage 2 PDF summary endpoint
│   │   ├── rag.py                 # Ingestion, retrieval preview, and RAG answer endpoints
│   │   └── research.py            # Stage 4 paper library and comparison endpoints
│   ├── schemas/
│   │   ├── agent.py               # Agent request settings, tool trace, and response validation
│   │   ├── qa.py                  # Stage 1 request/response validation
│   │   ├── documents.py           # Stage 2 response validation
│   │   ├── rag.py                 # Retrieval settings, citations, and RAG response models
│   │   └── research.py            # Stage 4 comparison and library models
│   ├── tools/
│   │   ├── __init__.py            # Read-only agent tool package
│   │   └── research_tools.py      # Local-paper search adapter and independent DDGS web search
│   └── services/
│       ├── agent_graph.py         # LangGraph planning, model decisions, tool loop, and final synthesis
│       ├── llm.py                 # Groq/Gemini chat adapter with automatic fallback (no OCR calls)
│       ├── embeddings.py          # Local 8-bit ONNX embedding and reranker models (fastembed)
│       ├── pdf_rendering.py       # PDFium text extraction and scan-page rendering
│       ├── document_ocr.py        # Page-aware extraction plus local OCR fallback
│       ├── local_ocr.py           # RapidOCR/ONNX Runtime engine, shared by PDF workflows
│       ├── summarization.py       # Stage 2 text splitting and map/reduce summaries
│       ├── rag_store.py           # LangChain chunks, embeddings, and persistent Chroma storage
│       └── retrieval.py           # BM25, vector search, RRF fusion, and cross-encoder reranking
├── data/chroma/                   # Created at runtime; persistent local vector database
├── deploy/
│   ├── demo_library/              # Curated public library (built from the allowlist; deployed)
│   ├── build_demo_library.py      # Builds a fresh library containing only allowlisted papers
│   ├── demo_papers.txt            # Allowlist of papers that may appear in the public demo
│   └── constraints.txt            # Exact package versions tested locally, used by the Docker build
├── Dockerfile                     # React build + FastAPI runtime with models baked in
├── render.yaml                    # Render Blueprint (free web service from the Dockerfile)
├── requirements.txt               # Backend, LangChain, LangGraph, Chroma, OCR, and model dependencies
├── .env                           # Local credentials/configuration; never commit
├── .env.example                   # Safe environment-variable template
├── .gitignore                     # Excludes credentials, model artifacts, and local database
└── README.md                      # Setup and architecture guide
```

Python `__init__.py` files mark the `app` folders as packages.

## End-to-end request flow

1. In **Documents → Add to library**, the React UI sends PDF files to `POST /api/v1/rag/ingest` and does not handle model credentials.
2. `app/routes/rag.py` checks the filename, PDF header, and 25 MB size limit.
3. `app/services/pdf_rendering.py` extracts selectable PDF text locally and renders only pages with little or no text. `app/services/document_ocr.py` passes those images to `app/services/local_ocr.py` (RapidOCR + ONNX Runtime). Pages never go to a model API for OCR, and page boundaries are preserved.
4. `rag_store.py` uses LangChain's `RecursiveCharacterTextSplitter` to create 1,000-character chunks with 150-character overlap. Page metadata is attached before splitting, so each chunk retains its source page.
5. The local ONNX embedding model (`app/services/embeddings.py`) converts each chunk into a vector on the local machine. `langchain-chroma` stores vectors, chunk text, and metadata in the persistent `data/chroma/` directory.
6. Stage 5 builds or reuses the cached BM25 text index and retrieves keyword candidates. Chroma independently embeds the question and finds vector candidates.
7. Hybrid mode merges the ranked lists with Reciprocal Rank Fusion (RRF). If enabled, a cached local cross-encoder reranks the bounded candidate pool against the question.
8. `POST /api/v1/rag/search` returns selected excerpts and retrieval scores without calling the language model, so each mode can be inspected independently.
9. `POST /api/v1/rag/ask` sends only the final excerpts to the language model. Its prompt treats document text as untrusted evidence, ignores instructions inside documents, and requires citations in the format `[filename, p. N]`.
10. The React UI displays the answer, retrieved evidence, and retrieval scores/ranks.

For Stage 4, the UI loads the indexed library from `/api/v1/research/papers`. On comparison, the API runs the selected BM25/vector/hybrid pipeline separately for each filename, optionally reranks each paper's bounded candidate set, groups the final evidence by paper, and sends it to the research comparison prompt. The response returns the analysis, exact passages, and retrieval signals for citation checking.

For Stage 6, `/api/v1/agent/run` first asks the language model for a short plan. LangGraph passes the goal and plan to the model with the enabled function definitions. The model may request local-paper retrieval, web search, or both; the graph runs each approved function, appends its result, and returns to the model. It stops when the model answers or the tool-call limit is reached, then returns the plan, answer, source register, citation warnings, count, and inspectable tool events to the UI.

## Deploy for free (Render)

The app ships as one Docker container that fits Render's free plan (512 MB RAM; the app peaks around 300 MB). The React UI and the API share one URL: `https://agentic-research-assistant-t1yl.onrender.com`.

1. Push this repository to GitHub. `.gitignore` keeps `.env`, `.venv/`, model caches, and the local `data/` library out of it.
2. On https://render.com (sign in with GitHub, no card needed), choose **New → Blueprint** and select the repository. `render.yaml` defines a free Docker web service.
3. When prompted, paste `GROQ_API_KEY` and `GEMINI_API_KEY`. Render stores them as private environment variables. The first build takes about 5–10 minutes.
4. Keep it awake: Render's free plan sleeps after 15 minutes without traffic. Add a free HTTP monitor at https://uptimerobot.com for `https://agentic-research-assistant-t1yl.onrender.com/health` with a 5-minute interval.

Every push to GitHub redeploys automatically. To change the public library, edit `deploy/demo_papers.txt`, run `python deploy/build_demo_library.py deploy/demo_library`, and push.

The container runs with `PUBLIC_DEMO=true`: API docs are hidden, each visitor is rate-limited, uploads are private to the visitor who added them and are removed after 24 hours (Render's free disk is also reset on restarts), scanned-page OCR is off to save memory, and the local models are preloaded at startup. Responses carry a strict Content Security Policy and other security headers, rate limiting uses Cloudflare's client IP, request sizes are capped, and model and provider details are not exposed to visitors.

## Current limits

Only pages without a useful text layer require OCR. OCR runs on the local CPU, so throughput depends on the computer and page resolution; poor scans, handwriting, and complex tables can reduce accuracy. The first search on a new machine downloads the two small ONNX models once; later searches reuse them. Model answer and summary requests use the configurable `LLM_TIMEOUT_SECONDS` (default 90, per provider attempt); this is separate from local retrieval. Locally, Chroma is one knowledge base; the public deployment keeps each visitor's uploads private and temporary. Retrieved excerpts are supplied as context but citations are generated by the language model, so check that each citation matches its displayed passage. Agent runs require provider support for chat-completions function calling, can make several model requests, and are bounded by a tool-call limit. Public web results can be incomplete or stale; verify important claims at their linked sources.

## Roadmap

1. **Complete:** LLM Q&A and PDF OCR/summarization.
2. **Complete:** RAG ingestion, local embeddings, Chroma retrieval, and citations.
3. **Complete:** Multi-paper comparisons, method/result analysis, limitations, and cited research gaps.
4. **Complete:** BM25, vector and hybrid retrieval, RRF fusion, cross-encoder reranking, and retrieval preview.
5. **Complete:** Bounded LangGraph planning and tools, local RAG and public web search.
6. **Complete:** Conversation memory across all sections, security hardening, and free public deployment on Render.
7. **Next:** Automated answer-quality evaluation.
