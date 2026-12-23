"""
main.py — Streamlit UI for Avuna.

Run:
    source venv/bin/activate
    streamlit run app/main.py
"""

import logging
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
from openai import RateLimitError  # what the Groq integration raises when a limit is hit
from src.utils.rate_limit import RateLimiter

logger = logging.getLogger("avuna")

MAX_QUESTION_CHARS = 500
EXAMPLES = [
    "Which company has the highest R&D spending?",
    "How much insurance float did Berkshire have at the end of 2025?",
    "Compare Microsoft Azure and Amazon AWS.",
    "How does Costco describe its membership program?",
]

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Avuna — SEC Filing Intelligence",
    page_icon="📋",
    layout="wide",
)


# ── Shared resources ──────────────────────────────────────────────────────────
# st.cache_resource runs each function once and shares the result with every visitor
@st.cache_resource(show_spinner="Starting Avuna...")
def load_backend():
    """Load the embedding model and connect to Pinecone (both are slow to start)."""
    from src.retrieval import query as backend  # importing this loads the embedding model
    return backend, backend.open_vector_store()


@st.cache_resource
def global_limiter():
    return RateLimiter(limit=200, window=60 * 60)  # everyone together: 200 per hour


@st.cache_resource
def daily_limiter():
    # Everyone together: 40 AI answers in any 24 hours, to stay inside Groq's free daily quota
    return RateLimiter(limit=40, window=24 * 60 * 60)


try:
    backend, vector_store = load_backend()
except Exception:
    logger.exception("Startup failed")  # details go to the server log only
    st.error("Avuna couldn't start. Please try again in a few minutes.")
    st.stop()

COMPANIES = backend.COMPANIES

# ── Session state: first load for this visitor ────────────────────────────────
if "limiter" not in st.session_state:
    st.session_state.limiter = RateLimiter(limit=10, window=10 * 60)  # 10 per 10 minutes
    st.session_state.companies = list(COMPANIES)  # all selected


def select_all():
    st.session_state.companies = list(COMPANIES)


def use_example(text: str):
    """Put an example in the question box and ask it straight away."""
    st.session_state.question = text
    st.session_state.ask_now = True


def check_limits() -> str | None:
    """Count this question. Returns a message if the visitor has to wait."""
    wait = st.session_state.limiter.try_add()
    if wait:
        return f"You've asked 10 questions in 10 minutes. Please try again in about {wait // 60 + 1} min."
    if global_limiter().try_add():
        st.session_state.limiter.undo()  # it wasn't asked, so don't count it for this visitor
        return "Avuna is very busy right now. Please try again later."
    return None


# ── Sidebar: company selector ─────────────────────────────────────────────────
with st.sidebar:
    st.title("📋 Avuna")
    st.caption("SEC Filing Intelligence")
    st.divider()

    st.subheader("Companies")
    st.caption("Select which filings to search")

    st.multiselect(
        "Companies",
        options=list(COMPANIES),
        format_func=lambda t: f"{COMPANIES[t]} ({t})",
        key="companies",
        placeholder="Type to search companies",
        label_visibility="collapsed",
    )
    st.button("Select all", on_click=select_all)

    st.divider()
    st.caption("Data: SEC EDGAR 10-K filings\nLLM: Groq GPT-OSS 120B\nEmbeddings: all-MiniLM-L6-v2")

# ── Main area ─────────────────────────────────────────────────────────────────
st.header("Ask a question about SEC filings")
st.caption("Searches the latest 10-K filings for the selected companies.")

question = st.text_area(
    label="Your question",
    key="question",
    placeholder="e.g. What was Apple's total revenue in 2025?\ne.g. Compare the main risks faced by Microsoft and NVIDIA.\ne.g. Which company has the highest R&D spending?",
    height=100,
    label_visibility="collapsed",
)

ask_clicked = st.button("Ask", type="primary", use_container_width=False)

st.caption("Or try an example:")
for i, (column, example) in enumerate(zip(st.columns(len(EXAMPLES)), EXAMPLES)):
    column.button(example, key=f"example_{i}", on_click=use_example, args=(example,),
                  use_container_width=True)

# pop() also clears the flag, so an example is only asked once
if st.session_state.pop("ask_now", False) or ask_clicked:
    question = question.strip()
    selected_tickers = st.session_state.companies

    if not question:
        st.warning("Please enter a question.")
    elif len(question) > MAX_QUESTION_CHARS:
        st.warning(f"Please keep questions under {MAX_QUESTION_CHARS} characters. "
                   f"Yours has {len(question)}.")
    elif not selected_tickers:
        st.error("Please select at least one company in the sidebar.")
    elif limit_message := check_limits():  # := stores the message and tests it in one step
        st.warning(limit_message)
    else:
        # Pass None when all companies are selected (searches whole index, slightly faster)
        tickers_arg = None if len(selected_tickers) == len(COMPANIES) else selected_tickers

        with st.spinner("Searching filings and generating answer..."):
            counted = False  # did this question use up one of today's AI answers?
            try:
                # Ranking questions come from the table, so they don't count towards the daily limit
                result = backend.answer_ranking(question, tickers_arg)
                if result is None:
                    if daily_limiter().try_add():
                        st.warning("Daily demo limit reached, try again tomorrow.")
                        st.stop()
                    counted = True
                st.caption(f"Searching: {backend.companies_searched(question, tickers_arg)}")
                if result is None:
                    result = backend.query(question, tickers=tickers_arg, vector_store=vector_store)
            except RateLimitError:
                if counted:
                    daily_limiter().undo()  # no answer was given, so don't count it
                logger.exception("Groq rate limit")
                st.warning("The AI service has reached its usage limit. Please try again in a few minutes.")
                st.stop()
            except Exception:
                if counted:
                    daily_limiter().undo()
                logger.exception("Query failed")
                st.error("Something went wrong while answering. Please try again.")
                st.stop()

        # ── Answer ────────────────────────────────────────────────────────────
        st.divider()
        st.subheader("Answer")
        # Streamlit reads text between two $ signs as a maths formula, so escape them
        st.write(result["answer"].replace("$", "\\$"))
        st.caption("Not financial advice. Answers come from SEC filings and may contain errors.")

        # ── Sources ───────────────────────────────────────────────────────────
        st.divider()
        with st.expander(f"View sources ({len(result['sources'])} chunks retrieved)"):
            for i, s in enumerate(result["sources"], 1):
                score_pct = f"{s['score'] * 100:.1f}%" if s["score"] else "n/a"
                st.markdown(
                    f"**{i}. {s['company']} ({s['ticker']}) — {s['form']} filed {s['date']}** "
                    f"— relevance: {score_pct}"
                )
                st.caption(s["text"].replace("$", "\\$") + "...")
                if i < len(result["sources"]):
                    st.divider()
