"""Week 1 v2 demo API: one compact `/ask` endpoint for the intro class.

Document ingest routes (/ingest-ui, /ingest) live in ingest_routes.py and are
included below, so everything runs in one service.

Run:
  uvicorn main:app --host 127.0.0.1 --port 8000 --reload
"""

import time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import APIError, OpenAI, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from ingest_routes import router as ingest_router
from embedding import embed_texts
from rag import build_messages
from vector_store import search

THIS_DIR = Path(__file__).resolve().parent
load_dotenv(THIS_DIR / ".env")
load_dotenv(THIS_DIR.parent / ".env")

app = FastAPI(title="Week 1 v2 /ask Demo")
app.include_router(ingest_router)
_client: OpenAI | None = None

ModelName = Literal["gpt-4o-mini", "gpt-4o", "o3-mini"]
DEFAULT_MODEL: ModelName = "gpt-4o-mini"
MODEL_PRICES_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "o3-mini": (0.0011, 0.0044),
}

class Source(BaseModel):
    """One chunk that was given to the AI. n matches the [n] the AI cites."""

    n: int
    file_name: str
    chunk_index: int
    score: float
    text: str

class Answer(BaseModel):
    """The model output shape we want every caller to receive."""

    answer: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    sources_needed: bool


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    model: ModelName | None = None
    use_documents: bool = True
    top_k: int = Field(default=4, ge=1, le=10)


class AttemptResult(BaseModel):
    attempt: int
    step: str
    ok: bool
    message: str
    raw_output: str | None = None
    validation_error: str | None = None


class AskResponse(BaseModel):
    answer: Answer
    tokens_used: int
    model: str
    latency_ms: int
    cost_usd: float
    attempts: list[AttemptResult]
    used_documents: bool
    sources: list[Source] = []


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def compute_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    input_per_1k, output_per_1k = MODEL_PRICES_PER_1K.get(
        model, MODEL_PRICES_PER_1K[DEFAULT_MODEL]
    )
    return (prompt_tokens / 1000 * input_per_1k) + (
        completion_tokens / 1000 * output_per_1k
    )


def usage_counts(completion) -> tuple[int, int, int]:
    usage = completion.usage
    if usage is None:
        return 0, 0, 0
    return usage.total_tokens, usage.prompt_tokens, usage.completion_tokens


# messages = the prompt builder's note (rag.py) when documents are on, or just the question when off.
def call_structured_model(messages: list[dict], model: ModelName) -> tuple[Answer, int, int, int]:
    completion = get_client().chat.completions.parse(
        model=model,
        messages= messages,
        response_format=Answer,
    )

    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise ValueError("Model returned no parseable structured output")

    total_tokens, prompt_tokens, completion_tokens = usage_counts(completion)
    return parsed, total_tokens, prompt_tokens, completion_tokens


@app.post("/ask")
def ask(body: AskRequest) -> AskResponse:
    model = body.model or DEFAULT_MODEL
    last_error: str | None = None
    attempts: list[AttemptResult] = []
    total_tokens_used = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    start = time.perf_counter()

    if(body.use_documents):
        try:
            vectors, _ = embed_texts([body.question])
        except APIError as exc:
            raise HTTPException(status_code=502, detail=f"Embedding the question failed: {exc.message}") from exc
        matches = search(vectors[0], top_k= body.top_k)
        messages = build_messages(body.question,matches)
    else:
        matches=[]
        messages=[{"role":"user","content":body.question}]
    for attempt in range(2):
        try:
            answer, tokens_used, prompt_tokens, completion_tokens = call_structured_model(
                messages, model
            )
            total_tokens_used += tokens_used
            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            attempts.append(
                AttemptResult(
                    attempt=attempt + 1,
                    step="structured_output",
                    ok=True,
                    message="Structured output matched the Answer schema.",
                )
            )

            latency_ms = int((time.perf_counter() - start) * 1000)
            cost_usd = compute_cost_usd(
                model, total_prompt_tokens, total_completion_tokens
            )
            return AskResponse(
                answer=answer,
                tokens_used=total_tokens_used,
                model=model,
                latency_ms=latency_ms,
                cost_usd=round(cost_usd, 6),
                attempts=attempts,
                used_documents=body.use_documents,
                sources=[
                    Source(
                        n=n,
                        file_name=match["file_name"],
                        chunk_index=match["chunk_index"],
                        score=match["score"],
                        text=match["text"],
                    )
                    for n, match in enumerate(matches, start=1)
                ],
            )
        except RateLimitError as exc:
            # Covers "no credits / billing missing" and real rate limits.
            # Retrying will not fix this, so stop immediately.
            raise HTTPException(
                status_code=429,
                detail="OpenAI rejected the request: no credits or rate limit reached. Check billing at platform.openai.com.",
            ) from exc
        except APIError as exc:
            # Any other OpenAI failure (bad key, network, server error).
            raise HTTPException(
                status_code=502,
                detail=f"OpenAI request failed: {exc}",
            ) from exc
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            attempts.append(
                AttemptResult(
                    attempt=attempt + 1,
                    step="structured_output",
                    ok=False,
                    message="Structured output failed validation.",
                    validation_error=str(exc),
                )
            )

    raise HTTPException(
        status_code=502,
        detail=f"Model response failed schema validation after retry: {last_error}",
    )
