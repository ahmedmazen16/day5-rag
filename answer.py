"""Full RAG: retrieve chunks with rag.py, then let Groq Generate the answer."""

import os
import sys

from dotenv import load_dotenv
from openai import APIConnectionError, AuthenticationError, OpenAI, RateLimitError

from rag import build_index, retrieve  # reuse our retrieval functions

load_dotenv()
api_key: str | None = os.getenv("GROQ_API_KEY")
model: str | None = os.getenv("MODEL")
if not api_key or not model:
    sys.exit("GROQ_API_KEY and MODEL must be set in .env")

client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1", timeout=30)

# The rule that makes RAG trustworthy: only use the given context.
SYSTEM_PROMPT: str = (
    "You answer questions about Nile Beans Coffee Co. using ONLY the context provided. "
    "If the answer is not in the context, reply exactly: I don't know. "
    "Keep answers short."
)


def answer(question: str, chunks: list[str], chunk_vectors) -> None:
    """Retrieve the top chunks, send them with the question to the LLM, print result."""
    results = retrieve(question, chunks, chunk_vectors)

    # "Augment" the prompt: paste the retrieved chunks in as numbered context.
    context: str = "\n\n".join(f"[Chunk {i}] {chunk}" for i, (_, chunk) in enumerate(results, start=1))
    user_message: str = f"Context:\n{context}\n\nQuestion: {question}"

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.0,  # factual task -> no creativity wanted
        )
    except AuthenticationError:
        sys.exit("Authentication failed: check GROQ_API_KEY in .env.")
    except RateLimitError:
        sys.exit("Rate limit hit: wait a minute and retry.")
    except APIConnectionError:
        sys.exit("Could not reach api.groq.com. Check your internet connection.")

    print(f"\nQ: {question}")
    print(f"A: {(response.choices[0].message.content or '(empty)').strip()}")
    print("Chunks used:")
    for i, (score, chunk) in enumerate(results, start=1):
        print(f"  [Chunk {i}] score={score:.3f}  {chunk[:70]}...")


if __name__ == "__main__":
    chunks, chunk_vectors = build_index()
    for q in [
        "What is the lead time for coffee beans?",
        "How many baristas per shift?",
        "Who is the CEO?",
    ]:
        answer(q, chunks, chunk_vectors)
