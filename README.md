# Avuna

> Institutional-grade financial intelligence. Open source.

Avuna is a RAG (Retrieval-Augmented Generation) system that lets you ask natural language questions across SEC filings from the top S&P 500 companies — and get answers grounded in the actual source documents.

---

## The Problem

Hedge funds and institutional investors use tools like Bloomberg Terminal ($24,000/year) to query financial filings at scale. Everyone else reads PDFs manually.

Avuna closes that gap. Built entirely on free, public SEC EDGAR data — the same filings Wall Street uses — and open source.

---

## What You Can Ask

- *"What did Apple say about iPhone demand in their last 10-K?"*
- *"Which companies flagged rising labor costs as a risk factor this quarter?"*
- *"How has Microsoft described its AI investment strategy across the last 4 filings?"*
- *"Which companies mentioned macro uncertainty but reported revenue growth?"*

---

## How It Works

SEC EDGAR API → Document Chunking → Embeddings → Pinecone
↓
User Query → Router → Retrieval → Groq LLM → Grounded Answer
↓
Ranking question → Financials table → Exact figures

1. **Ingest** — Pull 10-K filings directly from SEC EDGAR via edgartools
2. **Chunk** — Split documents into semantically meaningful segments
3. **Embed** — Convert chunks to vector embeddings (all-MiniLM-L6-v2)
4. **Retrieve** — Find the most relevant chunks for any query
5. **Generate** — Groq LLM produces an answer grounded in retrieved context

**Usage limits:** 10 questions per 10 minutes for each session, 200 per hour for everyone together, 40 AI-written answers per day for everyone together, and 500 characters per question. Ranking questions don't use the AI, so they don't count towards the daily 40.

**Ranking router:** simple ranking questions, like *"Which company has the most revenue?"*, skip text search and the LLM. They are answered from `facts/financials.json`: revenue, net income, operating income, R&D expense, total assets and cash for each company's latest fiscal year, taken from the XBRL data in its 10-K. Missing figures are listed as missing, never estimated.

---

## Data

All data sourced directly from SEC EDGAR — free, public, and legally accessible. No scraping. No paywalls.

**Coverage:** 25 large S&P 500 companies
**Companies:** Apple, Microsoft, NVIDIA, Amazon, Alphabet, Meta, Tesla, Broadcom, JPMorgan, UnitedHealth, Berkshire Hathaway, Eli Lilly, ExxonMobil, Visa, Johnson & Johnson, Mastercard, Procter & Gamble, Home Depot, Costco, AbbVie, Walmart, Bank of America, Netflix, Salesforce, Accenture
**Filing types:** 10-K (annual)

---

## Tech Stack

| Layer | Tool |
|-------|------|
| Data | SEC EDGAR via edgartools |
| Vector DB | Pinecone serverless |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| Orchestration | LlamaIndex |
| LLM | Groq (GPT-OSS 120B) |
| UI | Streamlit |
| Language | Python |

---

## Commands

Run these from the project folder with the virtual environment active:

| Command | What it does |
|---------|--------------|
| `streamlit run app/main.py` | Start the app |
| `python -m src.ingestion.sync --dry-run` | Show which companies have a newer 10-K, without changing anything |
| `python -m src.ingestion.sync` | Load any newer 10-Ks into Pinecone and update their financials |
| `python -m src.ingestion.sync --verify` | Check that every company's chunk count is complete |
| `python -m src.ingestion.sync --facts` | Rebuild `facts/financials.json` for all companies |
| `python eval.py` | Measure retrieval and ranking accuracy |
| `python eval.py --hard` | Grade the answers to 10 harder questions (makes 10 Groq calls, takes a few minutes) |

**Automatic jobs (GitHub Actions):**

- **Weekly sync** (Mondays, 10:00 UTC) loads any newer 10-Ks, verifies the chunk counts and commits `facts/financials.json` if it changed. It needs the repo secrets `PINECONE_API_KEY` and `EDGAR_IDENTITY`.
- **Keep app awake** (every 6 hours) opens the live app in a headless browser, because Streamlit puts apps to sleep after 12 hours without visitors.

---

## Evaluation

Results from `eval.py` on December 22, 2026:

- **Retrieval hit rate:** 22/22 (100%). A hit means a retrieved chunk from the right company contains the expected phrase. It was 20/22 until two test cases that didn't match the filings' wording were corrected; the search itself didn't change.
- **Hard questions:** 4.5/10 on average over two runs (December 23, 2026). These check that the final answer states the right fact, not just that a matching chunk was found, so they are a much tougher test than the 22/22.
- **Ranking questions:** 3/3 put the right company first, checked against `facts/financials.json`.

**Reranking was tested on December 23, 2026 and not added.** Reranking means a second model re-scores the search results. The version tested keeps the top 2 plain search results per company and fills the rest from 40 reranked candidates. Our limits were 690 MB of memory (Streamlit Cloud's guaranteed minimum) and 10 extra seconds for a two-company question.

| One CPU thread | Peak memory | Two-company search | Retrieval | Hard questions (2 runs) |
|---|---|---|---|---|
| No reranker (current) | 652 MB | about 1s | 22/22 | 4.5/10 |
| ms-marco-MiniLM-L-6-v2 | 1,107 MB | 22s | 22/22 | 6/10 |
| ms-marco-TinyBERT-L-2-v2 | 842 MB | 2s | 22/22 | not run, already over the memory limit |

MiniLM gives better answers, so it is worth another look on a server with more memory and CPU.

---

## Project Status

✅ Ingestion pipeline — 25 companies, 5,778 vectors in Pinecone
✅ Retrieval pipeline — cross-company querying with source citations
✅ Ranking router — exact figures from SEC XBRL data
✅ Streamlit UI — company selector, question input, grounded answers
🚧 Deployment — coming soon
🚧 10-Q quarterly filings — coming soon

---

## About the Name

Avuna (అవున) is a Telugu word meaning *"yes"* or *"really?"* — the response you get when you finally find the answer buried in a financial filing.

---

## Author

**Kushal Paritala** — [GitHub](https://github.com/kushalparitala-kp)
