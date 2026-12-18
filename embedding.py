from openai import OpenAI

EMBEDDING_MODEL = "text-embedding-3-small"

_client: OpenAI | None = None

def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI()
    return _client

def embed_texts(texts: list[str]) -> tuple[list[list[float]], int]:
    if not texts:
        return [],0
    response = get_client().embeddings.create(model=EMBEDDING_MODEL,input=texts)

    items = sorted(response.data, key=lambda item: item.index)
    embeddings = [item.embedding for item in items]
    return embeddings, response.usage.total_tokens