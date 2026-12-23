# Avuna — rules for Claude Code

Avuna is a RAG app over SEC 10-K filings: edgartools -> LlamaIndex chunks ->
all-MiniLM-L6-v2 embeddings -> Pinecone index "avuna" -> Groq llama-3.3-70b -> Streamlit UI.

## How to work
- Think before coding and state your assumptions.
- Keep code simple and minimal. No new frameworks unless asked.
- Make surgical edits only. Never rewrite a working file wholesale.
- Before changing anything, say how success will be checked (a test, a query, an eval run).
- After every change, give a 3-5 line plain-English summary: what changed, which file, why.
- The owner is a Python beginner: add short comments on non-obvious lines.

## Never
- Never print, log or commit anything from .env (API keys).
- Never commit the venv, data/ or storage/ folders.
- Never delete or re-create the Pinecone index without asking first.

## Layout
- config.py — loads .env, builds pc (Pinecone), llm (Groq), embed_model
- src/ingestion/ — fetcher.py (COMPANIES list + SEC fetch), chunker.py, indexer.py, bulk_ingest.py
- src/retrieval/query.py — per-company retrieval, then one LLM call
- app/main.py — Streamlit UI
- eval.py — retrieval hit-rate check; run it after any retrieval change
