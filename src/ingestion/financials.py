"""
financials.py — saves key yearly figures for each company to facts/financials.json.

The numbers come from XBRL: the machine-readable tags companies attach to the
figures in their 10-K. Ranking questions ("who has the most revenue?") use this
table, because text search only ever sees a few chunks of a few filings.

Missing figures are saved as null. They are never estimated.

Rebuild the whole table with:
    python -m src.ingestion.sync --facts
"""

import json
from datetime import date
from pathlib import Path

from src.ingestion.fetcher import COMPANIES, latest_filing

FACTS_PATH = Path(__file__).resolve().parents[2] / "facts" / "financials.json"

# For each metric, the XBRL tags to try. ORDER MATTERS: the first tag found wins.
METRIC_TAGS = {
    "revenue": [
        "us-gaap:Revenues",  # total revenue; tried first because Berkshire's tag below is only part of it
        "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
    ],
    "net_income": ["us-gaap:NetIncomeLoss", "us-gaap:ProfitLoss"],
    "operating_income": ["us-gaap:OperatingIncomeLoss"],
    "rd_expense": [
        # Tried first: J&J also uses the plain tag below, but only for a small side item
        "us-gaap:ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
        "us-gaap:ResearchAndDevelopmentExpense",
        "amzn:TechnologyAndInfrastructureExpense",
    ],
    "total_assets": ["us-gaap:Assets"],
    "cash": [
        "us-gaap:CashAndCashEquivalentsAtCarryingValue",
        "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
}

# Notes shown next to a figure when a company measures or labels it differently
TAG_NOTES = {
    "us-gaap:ProfitLoss": "includes any share belonging to minority owners",
    "us-gaap:ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost":
        "excludes acquired in-process R&D",
    "amzn:TechnologyAndInfrastructureExpense":
        'Amazon reports "technology and infrastructure", which is broader than R&D',
    "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents":
        "includes any restricted cash",
}
COMPANY_NOTES = {
    ("JPM", "revenue"): "net of interest expense, as banks report it",
    ("BAC", "revenue"): "net of interest expense, as banks report it",
    ("XOM", "revenue"): "total revenues and other income",
}


def _find_value(facts, tag: str, year_end: str):
    """Return the company-wide, full-year value for one tag, or None."""
    rows = facts[
        (facts["concept"] == tag)
        & ~facts["is_dimensioned"].fillna(False).astype(bool)  # skip segment/product breakdowns
        & facts["numeric_value"].notna()
    ]
    matches = []
    for row in rows.to_dict("records"):
        if row["period_type"] == "instant":  # balance sheet figure, measured on one day
            ok = str(row["period_instant"]) == year_end
        else:  # income figure: must cover a full year (52-53 weeks), not one quarter
            start, end = str(row["period_start"]), str(row["period_end"])
            days = (date.fromisoformat(end) - date.fromisoformat(start)).days
            ok = end == year_end and 350 <= days <= 380
        if ok:
            # "decimals" is the precision: -6 = rounded to millions, "INF" = exact
            matches.append((float(row["decimals"]), int(row["numeric_value"])))
    if not matches:
        return None

    # The same figure can appear rounded elsewhere in the filing, so use the most precise
    best = max(precision for precision, _ in matches)
    values = {value for precision, value in matches if precision == best}
    return values.pop() if len(values) == 1 else None  # conflicting values: don't guess


def extract_facts(ticker: str) -> dict:
    """Read one company's latest 10-K and return its row for the table."""
    filing = latest_filing(ticker)
    xbrl = filing.xbrl()
    facts = xbrl.facts.to_dataframe()
    year_end = str(xbrl.period_of_report)
    fiscal_year = facts.loc[facts["concept"] == "dei:DocumentFiscalYearFocus", "value"]

    metrics = {}
    for metric, tags in METRIC_TAGS.items():
        metrics[metric] = {"value": None, "tag": None, "note": None}
        for tag in tags:
            value = _find_value(facts, tag, year_end)
            if value is not None:
                note = COMPANY_NOTES.get((ticker, metric)) or TAG_NOTES.get(tag)
                metrics[metric] = {"value": value, "tag": tag, "note": note}
                break

    return {
        "company": COMPANIES[ticker],
        "fiscal_year": int(fiscal_year.iloc[0]),
        "fiscal_year_end": year_end,
        "filed": str(filing.filing_date),
        "metrics": metrics,
    }


def load_facts() -> dict:
    """Return the saved table, or an empty one if it hasn't been built yet."""
    if not FACTS_PATH.exists():
        return {}
    return json.loads(FACTS_PATH.read_text(encoding="utf-8"))


def refresh_facts(tickers: list[str]) -> dict:
    """Update the given tickers in financials.json. Returns {ticker: error} for failures."""
    table = load_facts()
    errors = {}
    for ticker in tickers:
        try:
            table[ticker] = extract_facts(ticker)
        except Exception as e:
            errors[ticker] = str(e)  # any earlier saved row is kept
    # Save in COMPANIES order so git diffs stay small and readable
    ordered = {t: table[t] for t in COMPANIES if t in table}
    FACTS_PATH.parent.mkdir(exist_ok=True)
    FACTS_PATH.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")
    return errors
