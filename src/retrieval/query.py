"""
query.py — retrieves relevant chunks from Pinecone and answers questions via Groq.

How retrieval works:
    1. Figure out which companies the question is about. First we look for
       company names or tickers in the question itself ("Apple", "MSFT").
       If none are named, we use the companies selected in the sidebar.
    2. Search Pinecone SEPARATELY for each of those companies, so every
       company gets its own slots. (One shared search let a single company
       take all the slots, which broke comparison questions.)
       Exception: if no company is named and more than 6 are selected, do
       one shared search instead, so the prompt fits Groq's usage limits.
    3. Merge all the chunks and make ONE LLM call to write the answer.

Usage:
    from src.retrieval.query import query
    result = query("Compare Apple and Microsoft's AI spending")
    print(result["answer"])
    print(result["sources"])
"""

import re
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import config
from src.ingestion.fetcher import COMPANIES

from llama_index.core import Settings, PromptTemplate
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.core.schema import NodeWithScore
from llama_index.core.vector_stores.types import (
    MetadataFilters,
    MetadataFilter,
    FilterOperator,
    VectorStoreQuery,
)
from llama_index.vector_stores.pinecone import PineconeVectorStore

Settings.llm = config.llm
Settings.embed_model = config.embed_model

INDEX_NAME = "avuna"

# With no company named and more companies than this selected, do one shared search
MAX_SEPARATE_SEARCHES = 6
SHARED_TOP_K = 10  # total chunks for that shared search

# Extra names people use for a company, beyond the name in COMPANIES.
# Keys are lowercase words to look for; values are tickers.
ALIASES = {
    "google": "GOOGL",
    "facebook": "META",
    "jp morgan": "JPM",
    "jpmorgan chase": "JPM",
    "unitedhealthcare": "UNH",
    "united health": "UNH",
    "berkshire": "BRK-B",
    "lilly": "LLY",
    "exxon": "XOM",
    "j&j": "JNJ",
    "p&g": "PG",
    "bofa": "BAC",
}

# Phrases where V, MA, HD or CRM is not a company, e.g. "Title V" or "Boston, MA".
# They are removed before we look for tickers.
NOT_TICKERS = re.compile(
    r"\b(?:Title|Part|Section|Class|Series) V\b"
    r"|\bV-\w+"  # "V-shaped"
    r"|\b(?:Boston|Cambridge), MA\b"
    r"|\bHD (?:video|TV|streaming)\b"
    r"|\bCRM (?:software|systems?)\b"
)

# The instructions given to the LLM along with the retrieved chunks.
QA_PROMPT = PromptTemplate(
    "You are a financial analyst answering questions from SEC filing excerpts.\n"
    "Each excerpt is labeled with the company, ticker, form and filing date.\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n"
    "Answer the question using ONLY the excerpts above. When the question "
    "involves several companies, cover each one by name. If the excerpts do "
    "not contain the information for a company, say so plainly instead of "
    "guessing. Quote exact figures when they appear.\n"
    "Question: {query_str}\n"
    "Answer: "
)


def detect_tickers(question: str) -> list[str]:
    """Return the tickers whose company name, alias or ticker appear in the question."""
    lowered = question.lower()
    ticker_text = NOT_TICKERS.sub(" ", question)
    found = []

    for ticker, name in COMPANIES.items():
        # \b = word boundary, so "meta" doesn't match inside "metadata"
        name_hit = re.search(rf"\b{re.escape(name.lower())}\b", lowered)
        # Tickers must be typed in capitals ("AAPL"), so normal words don't match
        ticker_hit = re.search(rf"\b{ticker}\b", ticker_text)
        if name_hit or ticker_hit:
            found.append(ticker)

    for alias, ticker in ALIASES.items():
        if ticker not in found and re.search(rf"\b{re.escape(alias)}\b", lowered):
            found.append(ticker)

    return found


def _choose_tickers(question: str, tickers: list[str] | None) -> list[str]:
    """Decide which companies to search: named ones first, else the sidebar selection."""
    allowed = tickers if tickers else list(COMPANIES)
    named = [t for t in detect_tickers(question) if t in allowed]
    return named if named else allowed


def _chunks_per_company(n_companies: int, top_k: int) -> int:
    """More companies -> fewer chunks each, so the LLM prompt stays a reasonable size."""
    if n_companies == 1:
        return top_k
    if n_companies <= 4:
        return 4
    return 2


def query(question: str, tickers: list[str] | None = None, top_k: int = 5) -> dict:
    """
    Answer a question using SEC filing data from Pinecone.

    Args:
        question — the natural language question to answer
        tickers  — companies allowed by the sidebar (e.g. ["AAPL", "MSFT"]).
                   None means all companies.
        top_k    — chunks to retrieve when only one company is searched

    Returns a dict with:
        answer   — the LLM's answer as a string
        sources  — list of source chunks used, each with text + metadata
    """
    vector_store = PineconeVectorStore(pinecone_index=config.pc.Index(INDEX_NAME))

    targets = _choose_tickers(question, tickers)
    per_company = _chunks_per_company(len(targets), top_k)

    # Embed the question once and reuse it for every company's search
    question_embedding = config.embed_model.get_query_embedding(question)

    # Each entry is (companies to search together, how many chunks to get)
    company_named = any(t in targets for t in detect_tickers(question))
    if not company_named and len(targets) > MAX_SEPARATE_SEARCHES:
        searches = [(targets, SHARED_TOP_K)]
    else:
        searches = [([t], per_company) for t in targets]

    nodes: list[NodeWithScore] = []
    for group, n_chunks in searches:
        result = vector_store.query(
            VectorStoreQuery(
                query_embedding=question_embedding,
                similarity_top_k=n_chunks,
                # IN = the chunk's ticker is any one of the companies in this group
                filters=MetadataFilters(filters=[
                    MetadataFilter(key="ticker", value=group, operator=FilterOperator.IN)
                ]),
            )
        )
        for node, score in zip(result.nodes, result.similarities or []):
            nodes.append(NodeWithScore(node=node, score=score))

    if not nodes:
        return {"answer": "No matching filing text was found for those companies.", "sources": []}

    synthesizer = get_response_synthesizer(llm=config.llm, text_qa_template=QA_PROMPT)
    response = synthesizer.synthesize(question, nodes=nodes)

    sources = [
        {
            "text": n.node.get_content()[:300],  # first 300 chars of each source chunk
            "ticker": n.node.metadata.get("ticker"),
            "company": n.node.metadata.get("company"),
            "form": n.node.metadata.get("form"),
            "date": n.node.metadata.get("date"),
            "score": round(n.score, 3) if n.score else None,
        }
        for n in nodes
    ]

    return {
        "answer": str(response),
        "sources": sources,
    }
