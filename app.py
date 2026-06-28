"""
app.py — Redrob Intelligent Candidate Ranker — Streamlit UI
============================================================
Run:
    streamlit run app.py
"""

import io
import json
import gzip
import time
import tempfile
import textwrap

import numpy as np
import pandas as pd
import streamlit as st
from docx import Document as DocxDocument


# ──────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ──────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Redrob · Intelligent Candidate Ranker",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────
# THEME / CUSTOM CSS
# ──────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Root palette ── */
:root {
    --bg:        #0d0f14;
    --surface:   #161a22;
    --border:    #252b38;
    --accent:    #6c63ff;
    --accent2:   #00d4aa;
    --text:      #e8eaf0;
    --muted:     #8892a4;
    --grade-a:   #00d4aa;
    --grade-b:   #6c63ff;
    --grade-c:   #f0b429;
    --grade-d:   #f46036;
    --grade-e:   #e63946;
}

/* ── Global overrides ── */
.stApp { background: var(--bg); color: var(--text); }
section[data-testid="stSidebar"] { background: var(--surface) !important; border-right: 1px solid var(--border); }

/* ── Header banner ── */
.rr-header {
    background: linear-gradient(135deg, #1a1f2e 0%, #0d1117 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    display: flex; align-items: center; gap: 1.5rem;
}
.rr-header-logo { font-size: 2.8rem; line-height: 1; }
.rr-header-title { font-family: 'Space Grotesk', sans-serif; font-size: 1.8rem; font-weight: 700; color: var(--text); }
.rr-header-sub   { font-size: 0.875rem; color: var(--muted); margin-top: 0.25rem; }
.rr-accent { color: var(--accent); }
.rr-accent2 { color: var(--accent2); }

/* ── Score pill ── */
.score-pill {
    display: inline-block;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}
.pill-a  { background: #003d31; color: var(--grade-a); border: 1px solid var(--grade-a); }
.pill-b  { background: #1e1a3d; color: var(--grade-b); border: 1px solid var(--grade-b); }
.pill-c  { background: #3d3100; color: var(--grade-c); border: 1px solid var(--grade-c); }
.pill-d  { background: #3d1a00; color: var(--grade-d); border: 1px solid var(--grade-d); }
.pill-e  { background: #3d0008; color: var(--grade-e); border: 1px solid var(--grade-e); }

/* ── Candidate card ── */
.cand-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 0.7rem;
    transition: border-color 0.2s;
}
.cand-card:hover { border-color: var(--accent); }
.cand-rank  { font-family: 'Space Grotesk', sans-serif; font-size: 1.6rem; font-weight: 700; color: var(--muted); min-width: 3rem; }
.cand-id    { font-size: 0.8rem; color: var(--muted); }
.cand-title { font-weight: 600; font-size: 1rem; color: var(--text); }
.cand-reason{ font-size: 0.82rem; color: var(--muted); margin-top: 0.35rem; line-height: 1.5; }

/* ── Metric cards ── */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
.metric-box {
    flex: 1; min-width: 130px;
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
}
.metric-val  { font-family: 'Space Grotesk', sans-serif; font-size: 1.8rem; font-weight: 700; color: var(--accent2); }
.metric-label{ font-size: 0.75rem; color: var(--muted); margin-top: 0.25rem; }

/* ── Score bar ── */
.bar-wrap { display: flex; align-items: center; gap: 0.5rem; margin: 0.2rem 0; }
.bar-label { font-size: 0.75rem; color: var(--muted); width: 90px; text-align: right; flex-shrink: 0; }
.bar-track { flex: 1; background: #1e2430; border-radius: 4px; height: 6px; overflow: hidden; }
.bar-fill-s { height: 100%; border-radius: 4px; background: var(--accent); }
.bar-fill-r { height: 100%; border-radius: 4px; background: var(--accent2); }
.bar-fill-b { height: 100%; border-radius: 4px; background: #f0b429; }
.bar-pct  { font-size: 0.72rem; color: var(--muted); width: 36px; }

/* ── Upload zone ── */
.upload-hint { font-size: 0.8rem; color: var(--muted); margin-top: 0.4rem; }

/* ── Streamlit overrides ── */
.stButton > button {
    background: var(--accent) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    width: 100%;
}
.stButton > button:hover { background: #5a52e0 !important; }
div[data-testid="stMetricValue"] { color: var(--accent2) !important; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────

GRADE_PILL = {
    "A": '<span class="score-pill pill-a">A</span>',
    "B": '<span class="score-pill pill-b">B</span>',
    "C": '<span class="score-pill pill-c">C</span>',
    "D": '<span class="score-pill pill-d">D</span>',
    "E": '<span class="score-pill pill-e">E</span>',
}

def grade(score: float) -> str:
    if score >= 0.88: return "A"
    if score >= 0.78: return "B"
    if score >= 0.65: return "C"
    if score >= 0.52: return "D"
    return "E"

def score_bar(label: str, value: float, kind: str = "s") -> str:
    pct = int(value * 100)
    cls = {"s": "bar-fill-s", "r": "bar-fill-r", "b": "bar-fill-b"}.get(kind, "bar-fill-s")
    return f"""
    <div class="bar-wrap">
        <div class="bar-label">{label}</div>
        <div class="bar-track"><div class="{cls}" style="width:{pct}%"></div></div>
        <div class="bar-pct">{pct}%</div>
    </div>"""

def load_records_from_upload(uploaded) -> list:
    name = uploaded.name
    raw  = uploaded.read()
    if name.endswith(".gz"):
        with gzip.open(io.BytesIO(raw), "rt", encoding="utf-8") as f:
            lines = f.readlines()
    else:
        lines = raw.decode("utf-8").splitlines()
    records = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return records

@st.cache_resource(show_spinner=False)
def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")

def run_ranking(records, jd_text, top_k, progress_bar, status_text):
    from ranker import rank_candidates

    def cb(pct, msg):
        progress_bar.progress(pct / 100)
        status_text.markdown(f"<span style='color:#8892a4;font-size:0.85rem'>⚙ {msg}</span>",
                             unsafe_allow_html=True)

    return rank_candidates(records, jd_text, top_k=top_k, include_debug=True, progress_cb=cb)

# ──────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙ Configuration")
    st.markdown("---")

    cand_file = st.file_uploader(
        "Candidates file",
        type=["jsonl", "gz"],
        help="candidates.jsonl or candidates.jsonl.gz — for large files (>200MB) use the path method below",
    )
    st.markdown('<div class="upload-hint">Accepts .jsonl or .jsonl.gz</div>', unsafe_allow_html=True)

    # Large file fallback — paste local path instead of uploading
    cand_path_input = st.text_input(
        "Or enter local file path (for files >200MB)",
        placeholder="/path/to/candidates.jsonl.gz",
        help="Use this if your file is too large to upload through the browser",
    )

    jd_file = st.file_uploader(
        "Job description",
        type=["md", "txt", "docx"],
        help="Accepts .md, .txt, or .docx Word files",
    )

    st.markdown("---")
    top_k = st.slider("Top K candidates", min_value=10, max_value=200, value=100, step=10)

    st.markdown("---")
    st.markdown("**Score weights**")
    sem_w  = st.slider("Semantic (embedding)",  0.0, 1.0, 0.50, 0.05)
    rule_w = st.slider("Rule-based (domain)",   0.0, 1.0, 0.35, 0.05)
    beh_w  = st.slider("Behavioral (signals)",  0.0, 1.0, 0.15, 0.05)
    total  = sem_w + rule_w + beh_w
    if abs(total - 1.0) > 0.01:
        st.warning(f"Weights sum to {total:.2f} — they'll be auto-normalised.")

    st.markdown("---")
    run_btn = st.button("🚀 Run Ranking")

# ──────────────────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────────────────

st.markdown("""
<div class="rr-header">
    <div class="rr-header-logo">🔍</div>
    <div>
        <div class="rr-header-title">
            <span class="rr-accent">Redrob</span> Intelligent Candidate Ranker
        </div>
        <div class="rr-header-sub">
            Hybrid semantic · domain-aware · behaviorally gated &nbsp;|&nbsp;
            <span class="rr-accent2">India Runs Hackathon 2026</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────
# STATE INIT
# ──────────────────────────────────────────────────────────

if "results_df" not in st.session_state:
    st.session_state.results_df = None
if "records_count" not in st.session_state:
    st.session_state.records_count = 0

# ──────────────────────────────────────────────────────────
# IDLE STATE
# ──────────────────────────────────────────────────────────

if not run_btn and st.session_state.results_df is None:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-val">🧠</div>
            <div class="metric-label">Semantic understanding<br>via sentence-transformers</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-val">⚖️</div>
            <div class="metric-label">Domain-aware rule scoring<br>with 8 weighted dimensions</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-box">
            <div class="metric-val">📊</div>
            <div class="metric-label">23 behavioral signals<br>as availability multiplier</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("👈 Upload your candidates file and job description in the sidebar, then click **Run Ranking**.")
    st.stop()

# ──────────────────────────────────────────────────────────
# RUN RANKING
# ──────────────────────────────────────────────────────────

if run_btn:
    if not cand_file and not cand_path_input.strip():
        st.error("Please upload a candidates file or enter a local file path.")
        st.stop()
    if not jd_file:
        st.error("Please upload a job description file.")
        st.stop()

    # Normalise weights
    total = sem_w + rule_w + beh_w
    if total == 0:
        sem_w, rule_w, beh_w = 0.50, 0.35, 0.15
        total = 1.0
    sem_w /= total; rule_w /= total; beh_w /= total

    # Patch weights into ranker module at runtime
    import ranker as _ranker
    _ranker.SEMANTIC_W = sem_w
    _ranker.RULE_W     = rule_w
    _ranker.BEHAV_W    = beh_w

    with st.spinner(""):
        status = st.empty()
        status.markdown("<span style='color:#8892a4'>Loading candidates …</span>", unsafe_allow_html=True)
        if cand_path_input and cand_path_input.strip():
            # Large file: read directly from disk path
            import os
            path = cand_path_input.strip()
            if not os.path.exists(path):
                st.error(f"File not found: {path}")
                st.stop()
            from ranker import load_candidates
            records = load_candidates(path)
        elif cand_file:
            records = load_records_from_upload(cand_file)
        else:
            st.error("Please upload a candidates file or enter a local path.")
            st.stop()
        st.session_state.records_count = len(records)

        if jd_file.name.endswith(".docx"):
            doc = DocxDocument(io.BytesIO(jd_file.read()))
            jd_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        else:
            jd_text = jd_file.read().decode("utf-8")

        prog_bar   = st.progress(0)
        status_txt = st.empty()

        df = run_ranking(records, jd_text, top_k, prog_bar, status_txt)

        prog_bar.empty()
        status_txt.empty()
        status.empty()

    st.session_state.results_df = df
    st.rerun()

# ──────────────────────────────────────────────────────────
# RESULTS
# ──────────────────────────────────────────────────────────

df = st.session_state.results_df
if df is None:
    st.stop()

n       = st.session_state.records_count
top_df  = df.head(100)
avg_sem = top_df["semantic_score"].mean()
avg_rule = top_df["rule_score"].mean()
n_grade_a = (top_df["score"].apply(grade) == "A").sum()

# ── Summary metrics ───────────────────────────────────────
st.markdown(f"""
<div class="metric-row">
    <div class="metric-box">
        <div class="metric-val">{n:,}</div>
        <div class="metric-label">Candidates processed</div>
    </div>
    <div class="metric-box">
        <div class="metric-val">{len(top_df)}</div>
        <div class="metric-label">Shortlisted</div>
    </div>
    <div class="metric-box">
        <div class="metric-val">{avg_sem:.2f}</div>
        <div class="metric-label">Avg semantic score</div>
    </div>
    <div class="metric-box">
        <div class="metric-val">{avg_rule:.2f}</div>
        <div class="metric-label">Avg rule score</div>
    </div>
    <div class="metric-box">
        <div class="metric-val">{n_grade_a}</div>
        <div class="metric-label">Grade A candidates</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────
tab_list, tab_chart, tab_export = st.tabs(["🏆 Shortlist", "📊 Score breakdown", "⬇ Export"])

# ── Tab 1: Shortlist ──────────────────────────────────────
with tab_list:
    search_q = st.text_input("🔎 Filter by candidate ID or reasoning keywords", "")

    filtered = top_df.copy()
    if search_q:
        q = search_q.lower()
        filtered = filtered[
            filtered["candidate_id"].str.lower().str.contains(q) |
            filtered["reasoning"].str.lower().str.contains(q)
        ]

    st.markdown(f"**{len(filtered)} candidates** shown")

    for _, row in filtered.iterrows():
        g      = grade(row["score"])
        pill   = GRADE_PILL[g]
        sem    = row.get("semantic_score", 0)
        rul    = row.get("rule_score", 0)
        beh    = row.get("behavioral_score", 0)
        reason = textwrap.shorten(row["reasoning"], width=180, placeholder="…")

        bars = (
            score_bar("Semantic",   sem, "s") +
            score_bar("Rule-based", rul, "r") +
            score_bar("Behavioral", beh, "b")
        )

        st.markdown(f"""
        <div class="cand-card">
            <div style="display:flex;align-items:flex-start;gap:1rem;">
                <div class="cand-rank">#{int(row['rank'])}</div>
                <div style="flex:1">
                    <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
                        <span class="cand-title">{row['candidate_id']}</span>
                        {pill}
                        <span style="margin-left:auto;font-family:'Space Grotesk';font-size:1.1rem;font-weight:700;color:#00d4aa">{row['score']:.4f}</span>
                    </div>
                    <div class="cand-reason">{reason}</div>
                    <div style="margin-top:0.6rem">{bars}</div>
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

# ── Tab 2: Score breakdown chart ──────────────────────────
with tab_chart:
    st.markdown("### Score distribution — top candidates")

    chart_df = top_df[["rank", "score", "semantic_score", "rule_score", "behavioral_score"]].copy()
    chart_df.columns = ["Rank", "Final", "Semantic", "Rule-based", "Behavioral"]
    chart_df = chart_df.set_index("Rank")
    st.line_chart(chart_df, use_container_width=True)

    st.markdown("### Dimension breakdown — top 20")
    dim_cols = [c for c in [
        "search_retrieval", "ranking_eval", "vector_infra",
        "production_scale", "exact_redrob_fit", "golden_redrob_fit",
    ] if c in top_df.columns]

    if dim_cols:
        dim_df = top_df.head(20)[["candidate_id"] + dim_cols].set_index("candidate_id")
        st.dataframe(dim_df.style.background_gradient(cmap="Blues", axis=None), use_container_width=True)

    st.markdown("### Grade distribution")
    grade_counts = top_df["score"].apply(grade).value_counts().reindex(["A","B","C","D","E"], fill_value=0)
    st.bar_chart(grade_counts)

# ── Tab 3: Export ─────────────────────────────────────────
with tab_export:
    st.markdown("### Download your submission")

    sub_df = top_df[["candidate_id", "rank", "score", "reasoning"]].copy()

    csv_bytes = sub_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇ Download submission.csv",
        data=csv_bytes,
        file_name="submission.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.markdown("### Full debug export (all columns)")
    debug_csv = top_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇ Download debug_results.csv",
        data=debug_csv,
        file_name="debug_results.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.markdown("**Submission preview** (first 10 rows)")
    st.dataframe(sub_df.head(10), use_container_width=True)
