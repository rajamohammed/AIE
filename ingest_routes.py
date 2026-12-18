"""Document ingest routes: upload page, browser upload, and JSON ingest.

main.py includes this router, so everything still runs in the one API service:
  GET  /ingest-ui         upload page (open in a browser)
  POST /ingest/upload     browser upload: saves to tmp/, then validates and reads it
  POST /ingest            validates a file that is already in tmp/
"""

import shutil
import uuid
from pathlib import Path

from docx import Document
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import APIError
from embedding import EMBEDDING_MODEL, embed_texts
from vector_store import get_collection, make_doc_id, upsert_chunks

THIS_DIR = Path(__file__).resolve().parent

# Uploaded files are saved under this folder.
TMP_DIR = THIS_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)  # create tmp/ at startup if it doesn't exist
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".doc", ".docx"}
TEXT_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)


router = APIRouter()


class IngestRequest(BaseModel):
    file_name: str = Field(min_length=1)
    file_path: str = Field(min_length=1)


class IngestResponse(BaseModel):
    file_name: str
    file_path: str
    file_content: str

class ChunkResponse(BaseModel):
    file_name: str
    file_path: str
    file_content: str
    chunk_count: int
    chunks: list[str]
    embedding_model: str
    total_tokens: int
    embedding_previews: list[list[float]]
    doc_id: str
    stored_chunks: int
    collection_count: int

def extract_text(path: Path) -> str:
    """Read the text of a supported file. Raises HTTPException if it can't."""
    ext = path.suffix.lower()
    try:
        if ext == ".txt":
            return path.read_text(encoding="utf-8", errors="replace")
        if ext == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        if ext == ".docx":
            doc = Document(str(path))
            return "\n".join(paragraph.text for paragraph in doc.paragraphs)
    except Exception as exc:  # corrupt or unreadable file
        raise HTTPException(status_code=422, detail=f"Could not read {path.name}: {exc}") from exc

    # Legacy .doc (Word 97-2003) has no reliable pure-Python reader.
    raise HTTPException(
        status_code=415,
        detail="Text extraction for .doc is not supported. Save the file as .docx and upload again.",
    )


def validate_and_read(body: IngestRequest) -> IngestResponse:
    # 1. The file must be inside the tmp folder (blocks paths like ../../etc/passwd).
    tmp_root = TMP_DIR.resolve()
    path = Path(body.file_path).expanduser().resolve()
    if not path.is_relative_to(tmp_root):
        raise HTTPException(status_code=403, detail="file_path must be inside the tmp folder.")

    # 2. The path must exist, and it must point to a file rather than a folder.
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No file exists at path: {body.file_path}")
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"Path is a folder, not a file: {body.file_path}")

    # 3. The name sent must match the file on disk.
    if path.name != Path(body.file_name).name:
        raise HTTPException(
            status_code=400,
            detail=f"file_name '{body.file_name}' does not match the file at file_path ('{path.name}').",
        )

    # 4. Supported format.
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Allowed: pdf, txt, doc, docx.",
        )

    # 5. Size limit.
    size = path.stat().st_size
    if size > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File is {size / (1024 * 1024):.2f} MB. The limit is 10 MB.",
        )

    # 6. Validation passed: read the content and return it.
    return IngestResponse(
        file_name=path.name,
        file_path=str(path),
        file_content=extract_text(path),
    )

def chunk_text(text: str ) -> list[str]:
    return TEXT_SPLITTER.split_text(text)

 
@router.post("/ingest", response_model=ChunkResponse)
async def ingest(file: UploadFile = File(...)) -> ChunkResponse:
    """Accept a browser upload, save it under tmp/, then run the same checks."""
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Allowed: pdf, txt, doc, docx.",
        )

    # Read one byte past the limit, so an oversized upload is caught without loading it all.
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is over the 10 MB limit.")

    folder = TMP_DIR / uuid.uuid4().hex
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    try:
        document =  validate_and_read(IngestRequest(file_name=name, file_path=str(path)))
        chunks = chunk_text(document.file_content)
        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No text found in this file (is it a scanned PDF?). Nothing was stored.",
            )
        try:
            embeddings, total_tokens = embed_texts(chunks)
        except APIError as exc:
            raise HTTPException(status_code=502, detail=f"Embedding failed: {exc.message}") from exc
       
        doc_id = make_doc_id(data)
        try:
            stored = upsert_chunks(
                doc_id = doc_id,
                file_name = document.file_name,
                chunks=chunks,
                embeddings=embeddings,
            )
            collection_count = get_collection().count()

        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Saving to Chroma failed: {exc}") from exc
        
        return ChunkResponse(
            file_name=document.file_name,
            file_path=document.file_path,
            file_content=document.file_content,
            chunk_count=len(chunks),
            chunks=chunks,
            embedding_model=EMBEDDING_MODEL,
            total_tokens=total_tokens,
            embedding_previews=[vector[:5] for vector in embeddings],            
            doc_id=doc_id,
            stored_chunks=stored,
            collection_count= collection_count
        )
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True)  # don't keep files that failed the checks
        raise


INGEST_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Document ingest</title>
<style>
body { font-family: system-ui, sans-serif; max-width: 760px; margin: 40px auto; padding: 0 16px; color: #1f2328; }
.box { border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; margin-top: 16px; }
.check { padding: 6px 10px; border-radius: 6px; margin: 6px 0; }
.ok { background: #dafbe1; color: #116329; }
.fail { background: #ffebe9; color: #82071e; }
button { background: #0969da; color: white; border: 0; padding: 8px 16px; border-radius: 6px; cursor: pointer; font-size: 1rem; }
button:disabled { background: #8c959f; cursor: not-allowed; }
pre { background: #f6f8fa; padding: 12px; border-radius: 6px; overflow: auto; white-space: pre-wrap; }
.chunk { border: 1px solid #d0d7de; border-radius: 6px; padding: 8px 10px; margin: 6px 0; white-space: pre-wrap; }
.chunk b { color: #57606a; }
.vec {display:block; margin-top:6px; font-family: monospace; font-size: 0.85rem; color: #6e7781;}
</style>
</head>
<body>
<h1>Document ingest</h1>
<p>Upload a PDF, TXT, DOC or DOCX file (max 10 MB).</p>

<label for="file"><b>Upload file</b></label><br>
<input type="file" id="file" accept=".pdf,.txt,.doc,.docx">

<div class="box">
  <h2>Validation</h2>
  <div id="validation">Choose a file to validate it.</div>
  <button id="process" disabled>Process file</button>
</div>

<div class="box" id="result-box" hidden>
  <h2>Ingest API result</h2>
  <p id="status"></p>
  <div id="summary"></div>
  <h3>File content</h3>
  <pre id="content"></pre>
   <h3 id="chunks-title">Chunks</h3>
  <div id="chunks"></div>
  <h3>Raw JSON</h3>
  <pre id="raw"></pre>
</div>

<script>
const ALLOWED = ["pdf", "txt", "doc", "docx"];
const MAX_BYTES = 10 * 1024 * 1024;
const fileInput = document.getElementById("file");
const validation = document.getElementById("validation");
const processBtn = document.getElementById("process");
let allPassed = false;

function addCheck(container, label, ok, message) {
  const div = document.createElement("div");
  div.className = "check " + (ok ? "ok" : "fail");
  div.textContent = label + ": " + message;
  container.appendChild(div);
}

fileInput.addEventListener("change", () => {
  validation.textContent = "";
  processBtn.disabled = true;
  allPassed = false;
  const file = fileInput.files[0];
  if (!file) {
    validation.textContent = "Choose a file to validate it.";
    return;
  }
  const ext = file.name.split(".").pop().toLowerCase();
  const formatOk = ALLOWED.includes(ext);
  const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
  const sizeOk = file.size <= MAX_BYTES;
  addCheck(validation, "Format", formatOk,
    formatOk ? "." + ext + " is allowed" : "Allowed formats: pdf, txt, doc, docx");
  addCheck(validation, "Size", sizeOk,
    sizeOk ? sizeMb + " MB (limit 10 MB)" : sizeMb + " MB is over the 10 MB limit");
  allPassed = formatOk && sizeOk;
  processBtn.disabled = !allPassed;
});

processBtn.addEventListener("click", async () => {
  const file = fileInput.files[0];
  if (!file || !allPassed) return;
  processBtn.disabled = true;
  processBtn.textContent = "Processing...";

  const body = new FormData();
  body.append("file", file);
  let status = 0;
  let data;
  try {
    const response = await fetch("/ingest", { method: "POST", body: body });
    status = response.status;
    const text = await response.text();
    try {
      data = JSON.parse(text);
    } catch (e) {
      data = { error: text };
    }
  } catch (err) {
    data = { error: "Cannot reach the API: " + err };
  }

  const resultBox = document.getElementById("result-box");
  const summary = document.getElementById("summary");
  const content = document.getElementById("content");
  resultBox.hidden = false;
  document.getElementById("status").textContent = status ? "HTTP " + status : "Not connected";
  summary.textContent = "";
  content.textContent = "";
  document.getElementById("chunks").textContent = "";

  if (status === 200) {
    addCheck(summary, "Result", true, "Ingested " + data.file_name);
    
    const p = document.createElement("p");
    p.textContent = "File path: " + data.file_path;
    summary.appendChild(p);
    content.textContent = data.file_content;
    
    const emb = document.createElement("p");
    emb.textContent = "Embedding Model: " + data.embedding_model + " . Tokens used : " + data.total_tokens;
    summary.appendChild(emb);  
    addCheck(summary, "Stored in Chroma", true,
    data.stored_chunks + " chunks saved (doc " + data.doc_id.slice(0, 8) + "…) · " +
    data.collection_count + " chunks in the database");
    
    document.getElementById("chunks-title").textContent = "Chunks (" + data.chunk_count + ")";
    data.chunks.forEach((text, i) => {
      const div = document.createElement("div");
      div.className = "chunk";
      const label = document.createElement("b");
      label.textContent = "#" + (i + 1) + " ";
      div.appendChild(label);
      div.appendChild(document.createTextNode(text));

      const vec = document.createElement("span");
      vec.className = "vec";
      const numbers = data.embedding_previews[i].map(n => n.toFixed(4)).join(", ");
      vec.textContent = data.embedding_previews[i].length + " numbers: [" + numbers + "]";
      div.appendChild(vec);

      document.getElementById("chunks").appendChild(div);
    });

  } else {
    addCheck(summary, "Error", false, data.detail || data.error || "Request failed");
  }
  document.getElementById("raw").textContent = JSON.stringify(data, null, 2);

  processBtn.disabled = false;
  processBtn.textContent = "Process file";
});
</script>
</body>
</html>
"""


@router.get("/ingest-ui", response_class=HTMLResponse)
def ingest_ui() -> HTMLResponse:
    """The upload page. Open http://127.0.0.1:8000/ingest-ui in a browser."""
    return HTMLResponse(INGEST_PAGE)
