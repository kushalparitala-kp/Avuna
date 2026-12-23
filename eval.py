"""
eval.py — measures how often retrieval finds the right filing text.

For each question we list the companies it is about and a phrase that the
right chunk should contain. A question "hits" for a company when at least one
retrieved chunk from that company contains the phrase. The script prints a
hit rate you can put in the README.

Run (from the repo root, with the venv active):
    python eval.py            # retrieval only, fast, no LLM calls
    python eval.py --answers  # also prints the LLM answer for each question
    python eval.py --hard     # 10 harder questions, graded on the LLM's answer (10 Groq calls)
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

# Harder questions, graded on facts in the FINAL ANSWER. Each fact was read in the filing first.
# (question, [patterns]). Every pattern must be found in the answer for it to pass.
# (?<![\d.,]) = "no digit just before", so 9% doesn't match inside 19% or 8.9%
HARD_CASES = [
    ("What share of Costco's U.S. and Canadian members keep their membership?",
     [r"(?<![\d.,])92\.3%"]),
    ("How much did Meta's virtual reality business reduce its 2025 operating profit?",
     [r"(?<![\d.,])(?:19\.(?:19\d*|2) billion|19,19\d million)"]),
    ("What were Netflix's total content obligations at the end of 2025?",
     [r"(?<![\d.,])(?:24(?:\.0\d*)? billion|24,0\d\d million|24,0\d\d,\d{3})"]),
    ("How much insurance float did Berkshire have at the end of 2025?",
     [r"(?<![\d.,])176(?:\.\d+)? billion"]),
    ("How did Microsoft's stake in OpenAI affect its fiscal 2026 net income?",
     # The amount AND the direction must be right: it raised net income. "reduced" or
     # "decreased" between the two words means the answer got the direction wrong.
     [r"(?:increas|boost|added|rais|lift|positiv)(?:(?!reduc|decreas).){0,200}?"
      r"(?<![\d.,])(?:5(?:\.0)? billion|4\.96\d* billion|4,963 million)"
      r"|(?<![\d.,])(?:5(?:\.0)? billion|4\.96\d* billion|4,963 million)"
      r"(?:(?!reduc|decreas).){0,80}?(?:increas|boost|gain|positiv)"]),
    ("How much did AbbVie's Humira sales fall in 2025?",
     [r"(?<![\d.,])49(?:\.[45])?%|(?<![\d.,])4,540|(?<![\d.,])4\.54 billion"]),
    ("How dependent are NVIDIA and Broadcom on their biggest customers?",
     [r"(?<![\d.,])22%", r"(?<![\d.,])14%", r"(?<![\d.,])50%"]),
    ("Who employs more people, Amazon or Walmart?",
     [r"1,576,000|1\.5[78]\d* million", r"(?<![\d.,])2\.1 million|2,100,000"]),
    # Currency basis: Visa reports 10% nominal (in US dollars) and 9% constant-dollar growth.
    # Mastercard reports 9% both in US dollars and in local currency. Either basis passes, but
    # each figure must follow its own company's name, with the other company not in between.
    ("Compare Visa and Mastercard on payments volume growth in their latest fiscal year.",
     [r"visa(?:(?!mastercard).){0,400}?(?<![\d.,])(?:10|9)%",
      r"mastercard(?:(?!visa).){0,400}?(?<![\d.,])9%"]),
    # Netflix stopped reporting this, so the right answer is to say there is no figure
    ("How many subscribers does Netflix have?",
     [r"\bnot?\b|n't\b|discontinued|no longer|stopped"]),
]
# If one of these appears, the question fails even when the right number is also there.
# Each one is a wrong claim the model has really made.
HARD_FORBIDDEN = {
    # Giving the change since 2024 ($1.46 billion) as the whole reduction
    "How much did Meta's virtual reality business reduce its 2025 operating profit?":
        r"reduc[^.]{0,80}1\.46 billion",
    # Saying OpenAI lowered net income (that was the year before, by $3.6 billion)
    "How did Microsoft's stake in OpenAI affect its fiscal 2026 net income?":
        r"(?:reduc|lower|pull|drag|negative)\w*(?:(?!3\.6).){0,120}?"
        r"(?:net.income(?! by \$3\.6)|4\.96|4,963|\b5(?:\.0)? billion)",
    # Giving Visa's U.S. growth (8%) without saying it is U.S. only
    "Compare Visa and Mastercard on payments volume growth in their latest fiscal year.":
        r"visa(?:(?!mastercard|u\.s\.).){0,250}?(?<![\d.,])8%",
    # Making up a subscriber count
    "How many subscribers does Netflix have?":
        r"\d[\d.,]* ?(?:million|billion)?(?: \w+){0,2} (?:subscribers|members|memberships)\b",
}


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


def grade_hard(question: str, patterns: list[str], answer: str) -> bool:
    """True if the answer contains every expected fact and nothing forbidden."""
    # Tidy the formatting first: drop bold marks, use normal spaces, and join "92.3 %" and "$ 5"
    text = re.sub(r"\s+", " ", answer.replace("*", "")).lower()
    text = re.sub(r"(?<=\d) %", "%", text).replace("$ ", "$")
    forbidden = HARD_FORBIDDEN.get(question)
    if forbidden and re.search(forbidden, text):
        return False
    return all(re.search(pattern, text) for pattern in patterns)


def run_hard() -> int:
    """Ask each hard question for real and grade the answer. Returns an exit code."""
    passed = errors = 0
    for question, patterns in HARD_CASES:
        try:
            answer = query(question)["answer"]
        except Exception as e:
            errors += 1  # e.g. a Groq limit: not a wrong answer, so report it separately
            print(f"[ERROR] {question}\n    {str(e)[:200]}\n")
            continue
        ok = grade_hard(question, patterns, answer)
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {question}")
        print("    " + " ".join(answer.split()) + "\n")  # full answer, so the marking can be checked
    print("-" * 60)
    print(f"Hard questions: {passed}/{len(HARD_CASES)}")
    if errors:
        print(f"INCOMPLETE: {errors} question(s) could not be asked, so this score is not valid")
    return 1 if errors else 0


def main():
    if "--hard" in sys.argv:
        sys.exit(run_hard())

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
