"""
sync.py — keeps Pinecone up to date with each company's latest original 10-K.

For each company:
    not indexed             -> ingest it
    newer filing available  -> ingest the new one, THEN delete the old vectors
    up to date              -> skip

Run (from the repo root, with the venv active):
    python -m src.ingestion.sync --dry-run   # report only, changes nothing
    python -m src.ingestion.sync --verify    # report only, and also check chunk counts (slower)
    python -m src.ingestion.sync --facts     # rebuild facts/financials.json for every company
    python -m src.ingestion.sync             # do it for real
"""

import sys
import time
from collections import Counter

import config
from src.ingestion.fetcher import COMPANIES, fetch_filing, latest_filing
from src.ingestion.chunker import filing_to_nodes
from src.ingestion.financials import load_facts, refresh_facts
from src.ingestion.indexer import DIMENSION, INDEX_NAME, get_or_create_index, ingest_nodes


def find_ids(index, filters: dict) -> list[str]:
    """Return the ids of all vectors matching a metadata filter."""
    # Pinecone needs a query vector even though we only care about the filter.
    # 10,000 is the most it returns at once; one filing is only a few hundred chunks.
    result = index.query(vector=[0.01] * DIMENSION, top_k=10000, filter=filters)
    return [match.id for match in result.matches]


def indexed_dates(index, ticker: str) -> Counter:
    """Return {filing date: number of chunks} currently stored for a ticker."""
    ids = find_ids(index, {"ticker": ticker})
    dates = Counter()
    for i in range(0, len(ids), 100):  # fetch in batches of 100 to keep requests small
        for vector in index.fetch(ids=ids[i:i + 100]).vectors.values():
            dates[vector.metadata["date"]] += 1
    return dates


def choose_action(dates: Counter, latest: str) -> str:
    """Decide what to do. Dates look like "2026-01-29", so they compare correctly as text."""
    if not dates:
        return "ingest"
    if max(dates) > latest:
        return "check"  # indexed filing is newer than SEC's latest original: a human should look
    if min(dates) < latest:
        return "update"
    return "skip"


def replace_filing(index, ticker: str, dates: Counter, latest: str) -> int:
    """Ingest the latest filing, then delete the older ones. Returns the new chunk count."""
    filing = fetch_filing(ticker)
    if filing["date"] != latest:
        raise RuntimeError(f"expected filing dated {latest}, got {filing['date']}")
    nodes = filing_to_nodes(filing)

    # If an earlier run was interrupted, clear its partial copy so chunks aren't doubled
    if latest in dates:
        index.delete(filter={"ticker": ticker, "date": latest})
        wait_for_count(index, ticker, latest, 0)

    ingest_nodes(nodes)
    # Only delete the old filing once every new chunk is really there
    wait_for_count(index, ticker, latest, len(nodes))

    for old_date in dates:
        if old_date != latest:
            index.delete(filter={"ticker": ticker, "date": old_date})
            wait_for_count(index, ticker, old_date, 0)
    return len(nodes)


def wait_for_count(index, ticker: str, date: str, expected: int) -> None:
    """Pinecone takes a few seconds to show changes, so check until the count is right."""
    for _ in range(30):
        found = len(find_ids(index, {"ticker": ticker, "date": date}))
        if found == expected:
            return
        time.sleep(2)
    raise RuntimeError(f"{ticker} {date}: found {found} chunks, expected {expected}")


def rebuild_facts() -> int:
    """Rebuild the financial figures for every company (doesn't touch Pinecone)."""
    errors = refresh_facts(list(COMPANIES))
    print(f"Financials saved for {len(COMPANIES) - len(errors)} of {len(COMPANIES)} companies")
    for ticker, error in errors.items():
        print(f"{ticker} FAILED: {error}")
    return 1 if errors else 0


def main() -> int:
    if "--facts" in sys.argv:
        return rebuild_facts()

    verify = "--verify" in sys.argv
    dry_run = verify or "--dry-run" in sys.argv  # verify never changes anything either
    # A dry run must change nothing, so it never creates a missing index
    index = config.pc.Index(INDEX_NAME) if dry_run else get_or_create_index()

    rows = []
    failed = False
    for ticker in COMPANIES:
        indexed = latest = "-"
        chunks = 0
        expected = "-"
        try:
            dates = indexed_dates(index, ticker)
            indexed = ", ".join(sorted(dates)) or "-"
            chunks = sum(dates.values())
            latest = str(latest_filing(ticker).filing_date)
            action = choose_action(dates, latest)
            if verify:
                # Download and chunk the filing (no embedding) to see how many chunks it makes
                expected = len(filing_to_nodes(fetch_filing(ticker)))
                if action == "skip":
                    action = "ok" if chunks == expected else "MISMATCH"
                if action != "ok":
                    failed = True
            if action in ("ingest", "update") and not dry_run:
                chunks = replace_filing(index, ticker, dates, latest)
                action += " (done)"

            # Keep the financial figures on the same filing as the text
            if load_facts().get(ticker, {}).get("filed") != latest:
                if dry_run:
                    action += ", facts outdated"
                else:
                    errors = refresh_facts([ticker])
                    if errors:
                        raise RuntimeError(f"text is synced, but facts failed: {errors[ticker]}")
                    action += ", facts updated"
        except Exception as e:
            # Keep going with the other companies, but report the failure
            action = f"FAILED: {e}"
            failed = True
        rows.append((ticker, indexed, latest, action, chunks, expected))

    title = "VERIFY" if verify else "DRY RUN"
    print(f"\n{title} - nothing was changed" if dry_run else "\nSync finished")
    # "Indexed" is the date found at the start; "Chunks" is the count at the end
    print(f"{'Ticker':<8}{'Indexed':<14}{'Latest':<14}{'Chunks':>6}{'Expected':>10}  Action")
    print("-" * 68)
    for ticker, indexed, latest, action, chunks, expected in rows:
        print(f"{ticker:<8}{indexed:<14}{latest:<14}{chunks:>6}{expected:>10}  {action}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
