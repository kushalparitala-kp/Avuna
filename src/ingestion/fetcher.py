"""
fetcher.py — fetches SEC filings for a given ticker using edgartools.

Usage:
    from src.ingestion.fetcher import fetch_filing
    date, text = fetch_filing("AAPL", form="10-K")
"""

import sys
import os

# Allow imports from the project root (e.g., "import config")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import config  # sets EDGAR identity as a side effect

from edgar import Company

# The 25 companies we support — maps ticker to readable name
COMPANIES = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "NVDA": "NVIDIA",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet",
    "META": "Meta",
    "TSLA": "Tesla",
    "AVGO": "Broadcom",
    "JPM": "JPMorgan",
    "UNH": "UnitedHealth",
    "BRK-B": "Berkshire Hathaway",
    "LLY": "Eli Lilly",
    "XOM": "ExxonMobil",
    "V": "Visa",
    "JNJ": "Johnson & Johnson",
    "MA": "Mastercard",
    "PG": "Procter & Gamble",
    "HD": "Home Depot",
    "COST": "Costco",
    "ABBV": "AbbVie",
    "WMT": "Walmart",
    "BAC": "Bank of America",
    "NFLX": "Netflix",
    "CRM": "Salesforce",
    "ACN": "Accenture",
}


def latest_filing(ticker: str, form: str = "10-K"):
    """Find the latest original filing (no amendments) without downloading its text."""
    if ticker not in COMPANIES:
        raise ValueError(f"{ticker} is not in the supported company list: {list(COMPANIES.keys())}")

    company = Company(ticker)
    # amendments=False skips 10-K/A filings, which often hold only part of the report
    filings = company.get_filings(form=form, amendments=False)
    filing = filings.latest(1)

    # Safety check: stop if nothing came back or it isn't exactly the form we asked for
    if filing is None or filing.form != form:
        raise ValueError(f"{ticker}: expected form {form}, got {filing.form if filing else 'nothing'}")

    return filing


def fetch_filing(ticker: str, form: str = "10-K") -> dict:
    """
    Fetch the latest filing of a given form type for a ticker.

    Returns a dict with:
        ticker      — e.g. "AAPL"
        company     — e.g. "Apple"
        form        — e.g. "10-K"
        date        — filing date as a string, e.g. "2024-11-01"
        text        — full plain text of the filing
    """
    filing = latest_filing(ticker, form)

    text = filing.text()
    date = str(filing.filing_date)

    return {
        "ticker": ticker,
        "company": COMPANIES[ticker],
        "form": form,
        "date": date,
        "text": text,
    }
