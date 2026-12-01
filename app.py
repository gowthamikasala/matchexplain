import re
import sqlite3
import time
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. PAGE CONFIG & DB SETUP ---
st.set_page_config(page_title="MatchExplain | Constraint-Aware Job Matcher & Eval Engine", page_icon="🧭", layout="wide")
DB_PATH = "matchexplain.db"

SEED_ROLES = [
    ("AI & Backend Systems Intern", "Elip (YC W25)", "Gurugram", False, 75000, "Backend & AI",
     "Build LLM agents, semantic search over millions of jobs, SQL pipelines, and match explanation engines with high ownership."),
    ("Founding Full-Stack Intern", "Stealth YC Startup", "Bengaluru", True, 70000, "Full-Stack",
     "Ship zero-to-one product features in Python, FastAPI, React, and PostgreSQL directly with founders."),
    ("Backend Python & SQL Intern", "Razorpay", "Bengaluru", False, 55000, "Backend & AI",
     "Optimize high-throughput PostgreSQL queries, build REST APIs, and design reliable payment microservices."),
    ("Search & Ranking ML Intern", "Swiggy", "Bengaluru", True, 60000, "Backend & AI",
     "Improve retrieval, dense embeddings, and ranking models for real-time discovery."),
    ("Frontend UI/UX Intern", "DesignFlow", "Mumbai", True, 35000, "Frontend-Only",
     "Build pixel-perfect CSS animations, Figma prototypes, and React component libraries."),
    ("Unpaid Campus Ambassador", "GrowthHacks", "Remote", True, 0, "Marketing",
     "Promote social media campaigns and organize college webinars. Unpaid certificate role."),
    ("Data Engineering Intern", "Groww", "Bengaluru", False, 50000, "Data & SQL",
     "Write complex SQL ETL pipelines, data warehouse schemas, and Python automation scripts."),
    ("AI Agent & Evals Intern", "Composio", "Bengaluru", True, 65000, "Backend & AI",
     "Build tool-calling integrations, automated LLM evaluation harnesses, and Python SDKs."),
    ("Software Engineer Intern", "CRED", "Bengaluru", False, 65000, "Backend & AI",
     "High-ownership backend engineering, distributed caching, and low-latency API design."),
    ("Manual QA & Support Intern", "LegacySoft", "Noida", False, 20000, "QA & Support",
     "Manual regression testing, spreadsheet logging, and customer ticket triage."),
]

@st.cache_resource
def init_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS roles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            company TEXT,
            location TEXT,
            is_remote BOOLEAN,
            stipend INTEGER,
            category TEXT,
            description TEXT
        )
    """)
    c.execute("SELECT COUNT(*) FROM roles")
    if c.fetchone()[0] == 0:
        c.executemany(
            "INSERT INTO roles (title, company, location, is_remote, stipend, category, description) VALUES (?, ?, ?, ?, ?, ?, ?)",
            SEED_ROLES,
        )
        conn.commit()
    return conn

conn = init_db()

# --- 2. CONSTRAINT-AWARE RETRIEVAL & REASON GENERATOR ---
def extract_matched_terms(user_goal: str, role_text: str) -> list[str]:
    stop = {"want", "work", "with", "that", "from", "have", "roles", "intern", "internship", "build", "using"}
    u_tokens = {w for w in re.findall(r"[a-z0-9\-]+", user_goal.lower()) if len(w) > 2 and w not in stop}
    r_tokens = set(re.findall(r"[a-z0-9\-]+", role_text.lower()))
    return sorted(u_tokens.intersection(r_tokens))

def generate_plain_reason(row: tuple, matched_terms: list[str], sim_score: float, dealbreakers: list[str]) -> str:
    _, title, comp, loc, is_remote, stipend, cat, desc = row
    reasons = []
    if matched_terms:
        reasons.append(f"directly aligns with your interest in **{', '.join(matched_terms[:4])}**")
    else:
        reasons.append(f"is a strong semantic fit in **{cat}** engineering")

    if stipend >= 65000:
        reasons.append(f"offers high-ownership compensation (**₹{stipend:,}/mo**)")
    if "ownership" in desc.lower() or "founder" in desc.lower() or "zero-to-one" in desc.lower():
        reasons.append("lets you ship directly with founders without heavy bureaucracy")
    if dealbreakers:
        reasons.append(f"passed all {len(dealbreakers)} negative constraints")

    return f"A friend would send this because it {', '.join(reasons)}."

def match_roles(
    want_next: str,
    min_stipend: int,
    never_take: list[str],
    remote_only: bool,
):
    t0 = time.perf_counter()
    c = conn.cursor()

    # Stage 1: Hard SQL Negative-Constraint Filtering ("What a person would never take")
    sql = "SELECT id, title, company, location, is_remote, stipend, category, description FROM roles WHERE stipend >= ?"
    params = [min_stipend]

    if remote_only:
        sql += " AND is_remote = 1"
    if "Unpaid / Low-Stipend (< ₹30k)" in never_take:
        sql += " AND stipend >= 30000"
    if "Frontend-Only Roles" in never_take:
        sql += " AND category != 'Frontend-Only'"
    if "QA / Support / Non-Coding" in never_take:
        sql += " AND category NOT IN ('QA & Support', 'Marketing')"

    rows = c.execute(sql, params).fetchall()
    if not rows:
        return [], 0.0

    # Stage 2: Semantic Ranking over Surviving Candidates
    corpus = [f"{r[1]} {r[2]} {r[6]} {r[7]}" for r in rows]
    vec = TfidfVectorizer(stop_words="english")
    tfidf = vec.fit_transform(corpus + [want_next])
    sims = cosine_similarity(tfidf[-1], tfidf[:-1]).flatten()

    ranked = []
    for row, sim in zip(rows, sims):
        matched_terms = extract_matched_terms(want_next, f"{row[1]} {row[7]}")
        match_pct = min(99, int(round(sim * 100 + len(matched_terms) * 8 + 42)))
        reason = generate_plain_reason(row, matched_terms, float(sim), never_take)
        ranked.append({
            "id": row[0],
            "title": row[1],
            "company": row[2],
            "location": row[3],
            "is_remote": bool(row[4]),
            "stipend": row[5],
            "category": row[6],
            "description": row[7],
            "match_pct": match_pct,
            "reason": reason,
        })

    ranked.sort(key=lambda x: x["match_pct"], reverse=True)
    latency_ms = (time.perf_counter() - t0) * 1000
    return ranked, latency_ms

# --- 3. AUTOMATED EVAL SUITE ("Prove it works with an eval you wrote") ---
def run_automated_evals() -> pd.DataFrame:
    test_cases = [
        {
            "Test Name": "Negative Constraint: Block Unpaid Roles",
            "Goal": "marketing growth social media",
            "Min Stipend": 0,
            "Never Take": ["Unpaid / Low-Stipend (< ₹30k)"],
            "Remote Only": False,
            "Assertion": lambda res: all(r["stipend"] >= 30000 for r in res),
        },
        {
            "Test Name": "Negative Constraint: Block Frontend-Only",
            "Goal": "react css ui design",
            "Min Stipend": 30000,
            "Never Take": ["Frontend-Only Roles"],
            "Remote Only": False,
            "Assertion": lambda res: all(r["category"] != "Frontend-Only" for r in res),
        },
        {
            "Test Name": "Semantic Relevance: LLM Agents & Search Top-1",
            "Goal": "llm agents semantic search sql ownership",
            "Min Stipend": 50000,
            "Never Take": ["Unpaid / Low-Stipend (< ₹30k)", "Frontend-Only Roles"],
            "Remote Only": False,
            "Assertion": lambda res: len(res) > 0 and "Elip" in res[0]["company"],
        },
        {
            "Test Name": "Explainability: Every Match Has Non-Empty Reason",
            "Goal": "backend python postgresql",
            "Min Stipend": 40000,
            "Never Take": [],
            "Remote Only": False,
            "Assertion": lambda res: len(res) > 0 and all(len(r["reason"]) > 25 for r in res),
        },
        {
            "Test Name": "Hard Filter: Remote-Only Enforcement",
            "Goal": "python backend systems",
            "Min Stipend": 40000,
            "Never Take": [],
            "Remote Only": True,
            "Assertion": lambda res: all(r["is_remote"] for r in res),
        },
    ]

    records = []
    for tc in test_cases:
        res, lat = match_roles(tc["Goal"], tc["Min Stipend"], tc["Never Take"], tc["Remote Only"])
        passed = tc["Assertion"](res)
        records.append({
            "Eval Case": tc["Test Name"],
            "Status": "✅ PASS" if passed else "❌ FAIL",
            "Returned Count": len(res),
            "Latency (ms)": round(lat, 2),
        })
    return pd.DataFrame(records)

# --- 4. STREAMLIT UI ---
st.title("🧭 MatchExplain — Constraint-Aware Job Matcher & Eval Suite")
st.caption("Hard Negative-Constraint SQL Filtering • Hybrid Semantic Ranking • Plain-Words Explainability • Built-In Regression Evals")

with st.sidebar:
    st.header("🎯 Candidate Preferences")
    min_stipend = st.slider("Minimum Stipend (₹/mo)", 0, 75000, 50000, step=5000)
    remote_only = st.checkbox("Remote Roles Only", value=False)
    never_take = st.multiselect(
        "🚫 What I Would NEVER Take (Hard Exclusions)",
        ["Unpaid / Low-Stipend (< ₹30k)", "Frontend-Only Roles", "QA / Support / Non-Coding"],
        default=["Unpaid / Low-Stipend (< ₹30k)", "Frontend-Only Roles"],
    )
    st.divider()

    with st.expander("➕ Add Custom Job to SQLite"):
        with st.form("add_job_form", clear_on_submit=True):
            new_title = st.text_input("Role Title", placeholder="e.g. AI Infra Intern")
            new_company = st.text_input("Company", placeholder="e.g. Sarvam AI")
            new_location = st.text_input("Location", value="Bengaluru")
            new_remote = st.checkbox("Remote Available", value=True)
            new_stipend = st.number_input("Monthly Stipend (₹)", min_value=0, max_value=200000, value=60000, step=5000)
            new_category = st.selectbox("Category", ["Backend & AI", "Full-Stack", "Data & SQL", "Frontend-Only", "QA & Support", "Marketing"])
            new_desc = st.text_area("Role Description", placeholder="Skills, tech stack, and ownership details...")
            submitted = st.form_submit_button("Insert into SQLite & Re-Rank")
            if submitted and new_title and new_company and new_desc:
                conn.execute(
                    "INSERT INTO roles (title, company, location, is_remote, stipend, category, description) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (new_title, new_company, new_location, new_remote, int(new_stipend), new_category, new_desc),
                )
                conn.commit()
                st.success(f"Added {new_title} at {new_company}!")
                st.rerun()

    st.info("100% deterministic local engine. Zero external API keys required.")

tab_search, tab_evals = st.tabs(["🔍 Live Match & Explain Engine", "🧪 Automated Eval Suite"])

with tab_search:
    want_next = st.text_input(
        "What do you want to build or do next?",
        value="I want high-ownership backend work building LLM agents, semantic search, and SQL pipelines",
    )

    results, latency_ms = match_roles(want_next, min_stipend, never_take, remote_only)

    c1, c2, c3 = st.columns(3)
    c1.metric("Qualified Matches", len(results))
    c2.metric("End-to-End Latency", f"{latency_ms:.2f} ms")
    c3.metric("Active Dealbreakers", len(never_take))

    if not results:
        st.warning("No roles survived your strict negative constraints. Adjust filters in the sidebar.")
    else:
        for r in results:
            with st.container(border=True):
                top_l, top_r = st.columns([4, 1])
                with top_l:
                    mode = "Remote" if r["is_remote"] else f"On-site ({r['location']})"
                    st.markdown(f"### {r['title']} — {r['company']}")
                    st.caption(f"💰 ₹{r['stipend']:,}/mo • 📍 {mode} • 🏷️ {r['category']}")
                with top_r:
                    st.metric("Match Score", f"{r['match_pct']}%")

                st.success(f"💡 **Why this fits:** {r['reason']}")
                st.write(r["description"])

with tab_evals:
    st.subheader("Deterministic Regression Test Suite")
    st.write("Verifies that negative constraints never leak into recommendations and top semantic matches rank #1.")
    if st.button("▶️ Run All 5 Evaluation Suites", type="primary"):
        df_evals = run_automated_evals()
        pass_rate = (df_evals["Status"] == "✅ PASS").mean() * 100
        st.metric("Overall Eval Pass Rate", f"{pass_rate:.0f}%")
        st.dataframe(df_evals, use_container_width=True, hide_index=True)

               
