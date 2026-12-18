# RAG and Internal Knowledge: Ask Questions About Your Own Documents

Upload a document (PDF, TXT or DOCX), then ask questions about it in plain English. The app finds the most relevant parts of your documents and has an AI model answer **only from those parts**, showing the sources it used. Untick one box and the same page answers from the model's general knowledge instead.

This pattern is called **RAG** (retrieval-augmented generation). It is built here with:

| Part | Tool |
|---|---|
| API | FastAPI (`main.py`, `ingest_routes.py`) |
| Ask page | Streamlit (`demo_page.py`) |
| Embeddings (text → numbers) | OpenAI `text-embedding-3-small` (1536 numbers per text) |
| Vector database | Chroma, stored on disk in `chroma/` |
| Answers | OpenAI `gpt-4o-mini` (also `gpt-4o`, `o3-mini`) with structured output |
| Text splitting | LangChain `RecursiveCharacterTextSplitter` |

---

## How it works

![Workflow: upload a document, then ask a question](docs/images/workflow.png)

### 1. Upload a document (once per file)

Open the upload page at `/ingest-ui` and choose a file. When you click **Process file**, `POST /ingest` does six things:

1. **Validate.** It checks the file type (pdf, txt, doc or docx) and size (10 MB or less), then saves it under `tmp/`.
2. **Read the text.** `.pdf` is read with `pypdf`, `.docx` with `python-docx`, `.txt` directly. Legacy `.doc` is not supported; save it as `.docx` first.
3. **Split into chunks** of about 800 characters, with 80 characters of overlap so a sentence cut at a boundary still appears whole in one chunk.
4. **Embed the chunks.** All the chunks go to OpenAI in one call, and each comes back as 1536 numbers that capture its meaning.
5. **Store them in Chroma.** Each chunk is saved with its vector, its text and a label: file name, chunk number, file type and upload time.
6. **Return the result.** The page shows the text, each chunk, and the first numbers of each vector.

Uploading the **same file again doesn't create duplicates**. The file gets a fingerprint (`doc_id`, a hash of its content), its old chunks are deleted, and the new ones are saved under the same ids. This "delete then upsert" step also stops old chunks lingering after you change the chunk size.

![Upload page after processing a file](docs/images/ingest-page.png)

### 2. Ask a question

On the Ask page (Streamlit), type a question and click **Ask**. The **Respond from internal knowledge** checkbox decides how `POST /ask` answers.

**Ticked (default): answer from your documents**

| Step | What happens | Where |
|---|---|---|
| 1 | The question is turned into 1536 numbers | `embedding.py`, `embed_texts()` |
| 2 | Chroma returns the 4 chunks whose vectors are closest in meaning | `vector_store.py`, `search()` |
| 3 | A prompt is built: rules, then the numbered chunks `[1]`–`[4]`, then the question | `rag.py`, `build_messages()` |
| 4 | The AI answers using only those chunks, citing `[1]`, `[2]` | `main.py`, `call_structured_model()` |
| 5 | The page shows the answer, confidence, tokens, cost, latency and a **Sources** list | `demo_page.py` |

The rules tell the AI to answer **only** from the chunks it was given. If the answer isn't there, it replies *"I couldn't find that in your documents."* with confidence 0 instead of making something up.

The **sources** come from the search results, not from the AI, so they always show the real chunks that were used.

**Unticked: general knowledge.** Only the question is sent to the AI. There's no search and no sources list.

![Ask page answering from an uploaded handbook, with sources](docs/images/ask-page.png)

*The screenshots use a made-up sample "employee handbook".*

---

## Project structure

```text
week-1v2/
├── main.py             # FastAPI app: /health and /ask (the RAG flow); includes the ingest routes
├── ingest_routes.py    # /ingest-ui (upload page) and /ingest (validate → read → chunk → embed → store)
├── embedding.py        # embed_texts(): text → OpenAI vectors
├── vector_store.py     # Chroma: get_collection(), make_doc_id(), upsert_chunks(), search()
├── rag.py              # build_messages(): rules + numbered chunks + question → prompt
├── demo_page.py        # Streamlit Ask page (switch, answer, sources)
├── smoke_test.py       # Starts the API and checks /health and /docs without calling OpenAI
├── requirements.txt
├── Dockerfile          # API image (uvicorn)
├── Dockerfile.web      # Ask page image (Streamlit)
├── docs/images/        # README images
├── tmp/                # Uploaded files (created at startup, git-ignored)
└── chroma/             # Vector database (created at startup, git-ignored)
```

## API endpoints

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Returns `{"status": "ok"}`, without calling OpenAI |
| GET | `/ingest-ui` | The upload page |
| POST | `/ingest` | Upload a file (form field `file`). Returns the text, chunks, `doc_id`, `stored_chunks`, `collection_count` |
| POST | `/ask` | Ask a question. Body: `question`, optional `model`, `use_documents` (default `true`), `top_k` (1–10, default 4) |
| GET | `/docs` | Interactive API documentation generated by FastAPI |

---

## Run it locally

### 1. Install


```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Always install with `-r requirements.txt`. It keeps OpenTelemetry below 1.46, which FastAPI needs. Installing `chromadb` on its own would upgrade it and break `/health`.

### 2. Add your OpenAI key

Create a file named `.env` in this folder:

```bash
OPENAI_API_KEY=sk-...
```

`.env` is git-ignored, so the key never goes to GitHub.

### 3. Start the API (terminal 1)

```bash
source .venv/bin/activate
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

Check it's running:

```bash
curl http://127.0.0.1:8000/health
```

### 4. Start the Ask page (terminal 2)

```bash
source .venv/bin/activate
API_BASE_URL=http://127.0.0.1:8000 streamlit run demo_page.py
```

`API_BASE_URL` tells the page where the API is. Without it, the page uses the deployed Render API.

### 5. Use it

1. Open **http://127.0.0.1:8000/ingest-ui**, upload a document, and click **Process file**.
2. Open **http://localhost:8501**, ask a question about it, and click **Ask**.
3. Untick **Respond from internal knowledge** and ask again to compare.

---

## Test from the command line

**Upload a file:**
```bash
curl -s -F "file=@my_notes.txt" http://127.0.0.1:8000/ingest
```

**Ask from your documents:**
```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days of annual leave do I get?"}'
```

**Ask from general knowledge:**
```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the capital of France?", "use_documents": false}'
```

**Check what's stored in Chroma** (no OpenAI call):
```bash
./.venv/bin/python -c "
from collections import Counter
from vector_store import get_collection
r = get_collection().get(include=['metadatas'])
for f, n in Counter(m['file_name'] for m in r['metadatas']).items(): print(n, f)"
```

**Search Chroma directly** (shows the chunks the AI would get; one small embedding call):
```bash
./.venv/bin/python -c "
from dotenv import load_dotenv; load_dotenv('.env')
from embedding import embed_texts; from vector_store import search
v, _ = embed_texts(['How many days of annual leave do I get?'])
for m in search(v[0], top_k=3): print(round(m['score'], 3), m['file_name'], 'chunk', m['chunk_index'], '|', m['text'][:70])"
```

**Smoke test** (starts the API and checks `/health` and `/docs`, no OpenAI call):
```bash
python smoke_test.py
```

---

## Settings you can change

| Setting | Where | Default |
|---|---|---|
| Chunk size / overlap | `TEXT_SPLITTER` in `ingest_routes.py` | 800 / 80 characters |
| Max upload size | `MAX_UPLOAD_BYTES` in `ingest_routes.py` | 10 MB |
| Embedding model | `EMBEDDING_MODEL` in `embedding.py` | `text-embedding-3-small` |
| Chunks sent to the AI | `top_k` in the `/ask` request | 4 |
| Answer rules | `SYSTEM_PROMPT` in `rag.py` | answer only from context, cite `[n]` |

If you change the chunk size or the embedding model, upload your documents again. If you change the embedding model, also delete the `chroma/` folder first: vectors from different models can't be compared.

## Cost

With `gpt-4o-mini`, a question answered from documents uses about 500–3,500 tokens, depending on chunk length. That's roughly $0.0001–$0.0005 per question. Embedding documents costs very little: about $0.02 per million tokens, so even a 600-page PDF costs about a cent.

