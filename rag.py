"""Prompt builder: writes the note the AI reads when answering from your documents.

Where this file sits in the "Respond from internal knowledge" flow (inside /ask in main.py):

  1. embedding.py     embed_texts([question])           question text  -> vector (1536 numbers)
  2. vector_store.py  search(vector)                    vector         -> best matching chunks
  3. rag.py           build_messages(question, chunks)  question text + chunks -> messages for the AI   <-- THIS FILE
  4. main.py          call_structured_model(messages)   messages       -> answer

This file never sees the vector and never calls OpenAI or Chroma. It only arranges text,
so it can be tested on its own for free.
"""

# The ground rules for the AI. They are sent as the "system" message, which the AI
# treats as instructions that outrank anything in the user message.
SYSTEM_PROMPT = """You answer questions using ONLY the numbered context passages provided.
Rules:
- Do not use outside knowledge.
- If the context does not contain the answer, reply exactly: "I couldn't find that in your documents." and set confidence to 0.
- Cite the passages you used with their numbers, like [1] or [2][3].
- Set confidence between 0 and 1 based on how fully the context answers the question."""


def format_context(matches: list[dict]) -> str:
    """Turn the search results into numbered passages the AI can cite.

    `matches` is exactly what search() in vector_store.py returns, for example:
      [{"text": "1. A big book...", "file_name": "Handouts for Book.pdf", "chunk_index": 37, "score": 0.42}, ...]

    Result (one block per chunk, blank line between blocks):
      [1] (Handouts for Book.pdf, chunk 37)
      1. A big book...

      [2] (Handouts for Book.pdf, chunk 36)
      ...
    """
    blocks = []
    # enumerate(..., start=1) gives a counter with each item: n = 1, 2, 3...
    # The AI cites these numbers, and [1] always means matches[0], [2] means matches[1], and so on.
    for n, match in enumerate(matches, start=1):
        blocks.append(
            f"[{n}] ({match['file_name']}, chunk {match['chunk_index']})\n{match['text']}"
        )
    # Glue the blocks together with a blank line between them.
    return "\n\n".join(blocks)


def build_messages(question: str, matches: list[dict]) -> list[dict]:
    """Build the full messages list for OpenAI: rules first, then the chunks, then the question.

    Called from /ask in main.py when "Respond from internal knowledge" is on:
      question = the text the user typed on the Ask page
      matches  = the chunks search() found for that question
    The returned list goes straight to call_structured_model() in main.py.
    """
    return [
        # Message 1: the rules (system message).
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        # Message 2: the numbered chunks, then the question (user message).
        # The context comes before the question so the AI reads the pages first.
        {
            "role": "user",
            "content": f"Context:\n{format_context(matches)}\n\nQuestion: {question}",
        },
    ]
