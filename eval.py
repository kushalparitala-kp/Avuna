"""
eval.py — measures how often retrieval finds the right filing text.

For each question we list the companies it is about and a phrase that the
right chunk should contain. A question "hits" for a company when at least one
retrieved chunk from that company contains the phrase. The script prints a
hit rate you can put in the README.

Run (from the repo root, with the venv active):
    python eval.py            # retrieval only, fast, no LLM calls
    python eval.py --answers  # also prints the LLM answer for each question
"""

import re
import sys
from src.ingestion.financials import load_facts
from src.retrieval.query import answer_ranking, query, detect_tickers, _choose_tickers, _chunks_per_company, INDEX_NAME
import config
from llama_index.core.vector_stores.types import MetadataFilters, MetadataFilter, VectorStoreQuery
from llama_index.vector_stores.pinecone import PineconeVectorStore

# (question, {ticker: phrase the right chunk should contain})
CASES = [
    ("What does Apple say about iPhone sales?", {"AAPL": "iphone"}),
    ("How is Microsoft's Azure business described?", {"MSFT": "azure"}),
    ("What drives NVIDIA's Data Center revenue?", {"NVDA": "data center"}),
    ("How does Amazon describe AWS?", {"AMZN": "aws"}),
    ("What is Google Cloud and how does Alphabet report it?", {"GOOGL": "google cloud"}),
    ("What are Meta's Reality Labs losses?", {"META": "reality labs"}),
    ("What does Tesla say about its Gigafactories?", {"TSLA": "gigafactor"}),
    ("How does Broadcom describe the VMware acquisition?", {"AVGO": "vmware"}),
    ("What are JPMorgan's main business segments?", {"JPM": "community banking"}),
    ("What does Optum do for UnitedHealth?", {"UNH": "optum"}),
    ("Compare Microsoft Azure and Amazon AWS.", {"MSFT": "azure", "AMZN": "aws"}),
    ("How did Microsoft and Apple compare in AI investment?", {"MSFT": "AI", "AAPL": "artificial intelligence"}),
    ("Compare NVIDIA and Broadcom on AI chips.", {"NVDA": "AI", "AVGO": "AI"}),
    ("What risks do Tesla and Apple list about China?", {"TSLA": "china", "AAPL": "china"}),
    ("What does Netflix say about attracting and retaining members?", {"NFLX": "retain members"}),
    ("How does Costco describe its membership program?", {"COST": "membership fee"}),
    ("What does ExxonMobil say about its Upstream business?", {"XOM": "upstream"}),
    ("What drives Visa's payments volume?", {"V": "payments volume"}),
]

# (question, metric in facts/financials.json). The right answer is worked out from the table.
RANKING_CASES = [
    ("Which company has the highest R&D spending?", "rd_expense"),
    ("Which company has the most revenue?", "revenue"),
    ("Which company has the most cash?", "cash"),
]


def retrieve(question: str) -> list:
    """Same retrieval as query.py, without the LLM call (fast and free)."""
    store = PineconeVectorStore(pinecone_index=config.pc.Index(INDEX_NAME))
    targets = _choose_tickers(question, None)
    k = _chunks_per_company(len(targets), 5)
    emb = config.embed_model.get_query_embedding(question)
    chunks = []
    for t in targets:
        res = store.query(VectorStoreQuery(
            query_embedding=emb, similarity_top_k=k,
            filters=MetadataFilters(filters=[MetadataFilter(key="ticker", value=t)]),
        ))
        chunks += [(n.metadata.get("ticker"), n.get_content()) for n in res.nodes]
    return chunks


def matches(phrase: str, text: str) -> bool:
    """True if the chunk text contains the phrase."""
    if phrase == "AI":
        # \b = word boundary, so "AI" counts but "said" or "MAIN" doesn't
        return re.search(r"\bAI\b", text) is not None
    return phrase in text.lower()


def main():
    show_answers = "--answers" in sys.argv
    checks = hits = 0

    for question, expected in CASES:
        chunks = retrieve(question)
        for ticker, phrase in expected.items():
            checks += 1
            ok = any(t == ticker and matches(phrase, text) for t, text in chunks)
            hits += ok
            print(f"[{'HIT ' if ok else 'MISS'}] {ticker:5} '{phrase}'  <- {question}")
        if show_answers:
            print("   ANSWER:", query(question)["answer"][:400].replace("\n", " "), "\n")

    print("-" * 60)
    print(f"Retrieval hit rate: {hits}/{checks} = {hits / checks:.0%}")

    # Ranking questions don't use retrieval, so they get their own score
    print()
    facts = load_facts()
    ranking_hits = 0
    for question, metric in RANKING_CASES:
        values = {t: row["metrics"][metric]["value"] for t, row in facts.items()}
        expected = max((t for t in values if values[t] is not None), key=values.get)
        result = answer_ranking(question)  # None means the router missed the question
        first = result["sources"][0]["ticker"] if result else None
        ranking_hits += first == expected
        print(f"[{'HIT ' if first == expected else 'MISS'}] {expected:5} came first  <- {question}")
    print(f"Ranking questions: {ranking_hits}/{len(RANKING_CASES)}")


if __name__ == "__main__":
    main()
