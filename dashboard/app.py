"""
AI Industry Intelligence Dashboard — Streamlit app
Run: streamlit run dashboard/app.py
"""

import os
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="AI Industry Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* ── Base ── */
    html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
        background-color: #0a0c14 !important;
    }
    [data-testid="stSidebar"] {
        background-color: #0f1117 !important;
        border-right: 1px solid #1e2130;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }

    /* ── Typography ── */
    h1 {
        font-size: 2.2rem !important;
        font-weight: 800 !important;
        background: linear-gradient(90deg, #a78bfa, #60a5fa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem !important;
    }
    h2 {
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        color: #94a3b8 !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 2rem !important;
    }
    h3 { color: #e2e8f0 !important; }

    /* ── KPI cards ── */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #1a1f35, #1e2130);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 1.2rem 1.4rem !important;
    }
    [data-testid="metric-container"] label {
        color: #64748b !important;
        font-size: 0.75rem !important;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: #e2e8f0 !important;
        font-size: 1.9rem !important;
        font-weight: 700 !important;
    }

    /* ── Thesis box ── */
    .thesis-box {
        background: linear-gradient(135deg, #13172b, #1a1f35);
        border-left: 3px solid #7c6af7;
        border-radius: 10px;
        padding: 1.2rem 1.6rem;
        margin-bottom: 2rem;
        font-size: 0.95rem;
        color: #c7d2fe;
        line-height: 1.75;
    }

    /* ── Signal cards ── */
    .signal-card {
        background: linear-gradient(135deg, #12172a, #1a1f35);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        margin-bottom: 1rem;
        transition: border-color 0.2s;
    }
    .signal-card:hover { border-color: #7c6af7; }
    .signal-label {
        color: #7c6af7;
        font-weight: 700;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-bottom: 0.3rem;
    }

    /* ── Divider ── */
    hr { border-color: #1e2130 !important; }

    /* ── Sidebar nav ── */
    [data-testid="stRadio"] label {
        font-size: 0.9rem !important;
        color: #94a3b8 !important;
        padding: 0.3rem 0 !important;
    }
    [data-testid="stRadio"] label:hover { color: #e2e8f0 !important; }

    /* ── Dataframe ── */
    [data-testid="stDataFrame"] {
        border: 1px solid #1e2130;
        border-radius: 8px;
    }

    /* ── Selectbox ── */
    [data-testid="stSelectbox"] > div > div {
        background: #1e2130 !important;
        border: 1px solid #2d3748 !important;
        border-radius: 8px !important;
    }

    /* ── Caption text ── */
    .stCaption, [data-testid="stCaptionContainer"] {
        color: #475569 !important;
        font-size: 0.82rem !important;
    }
</style>
""", unsafe_allow_html=True)

CATEGORY_COLORS = {
    "Orchestration":   "#7c6af7",
    "Multi-Agent":     "#f97316",
    "API SDK":         "#22d3ee",
    "Infra":           "#4ade80",
    "Local Inference": "#facc15",
}

SECTOR_COLORS = {
    "LLM / Foundation Model": "#7c6af7",
    "Agent / Automation":     "#f97316",
    "Dev Tools":              "#22d3ee",
    "Data / Analytics":       "#4ade80",
    "Vertical AI":            "#facc15",
    "Infrastructure":         "#f43f5e",
    "Other":                  "#94a3b8",
}


# ── Data loaders ──────────────────────────────────────────────────────────────

@st.cache_data
def load_repos():
    p = "data/raw/github_repos.csv"
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

@st.cache_data
def load_commits():
    p = "data/raw/github_commits.csv"
    if not os.path.exists(p):
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["week_date"] = pd.to_datetime(df["week_date"])
    return df

@st.cache_data
def load_star_history():
    p = "data/raw/github_star_history.csv"
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

@st.cache_data
def load_hf_top():
    p = "data/raw/hf_top_models.csv"
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

@st.cache_data
def load_hf_tasks():
    p = "data/raw/hf_by_task.csv"
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

@st.cache_data
def load_hf_monthly():
    p = "data/raw/hf_monthly_releases.csv"
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

@st.cache_data
def load_yc():
    p = "data/raw/yc_ai_companies.csv"
    if not os.path.exists(p):
        return pd.DataFrame()
    try:
        df = pd.read_csv(p)
        if df.empty or len(df.columns) < 2:
            return pd.DataFrame()
        df["batch_year"] = df["batch"].str.extract(r"(\d{2})$").astype(float) + 2000
        df["batch_season"] = df["batch"].str.extract(r"^([WS])")
        return df
    except Exception:
        return pd.DataFrame()

def no_data():
    st.warning("No data yet — run `python scripts/collect_data.py` first.")


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="padding: 0.5rem 0 1.2rem;">
        <div style="font-size:1.3rem;font-weight:800;background:linear-gradient(90deg,#a78bfa,#60a5fa);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
            ⚡ AI Intelligence
        </div>
        <div style="font-size:0.72rem;color:#475569;margin-top:0.25rem;letter-spacing:0.05em;">
            ECOSYSTEM MONITOR
        </div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("Navigate", [
        "🏠  Overview",
        "🐙  GitHub Ecosystem",
        "🤗  HuggingFace Models",
        "🚀  YC AI Startups",
        "⚡  Strategic Signals",
    ], label_visibility="collapsed")
    page = page.split("  ", 1)[1]  # strip emoji prefix

    st.markdown("<hr style='border-color:#1e2130;margin:1rem 0'>", unsafe_allow_html=True)

    df_repos = load_repos()
    if not df_repos.empty and "fetched_at" in df_repos.columns:
        st.markdown(f"""
        <div style="font-size:0.72rem;color:#475569;">
            LAST UPDATED<br>
            <span style="color:#94a3b8;font-weight:600;">{df_repos['fetched_at'].iloc[0][:10]}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<hr style='border-color:#1e2130;margin:1rem 0'>", unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.75rem;color:#334155;line-height:1.6;">
        Tracks the AI tooling stack evolution:<br>
        API → Agent → Orchestration
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════

if page == "Overview":
    st.markdown("""
    <div style="margin-bottom:0.2rem;">
        <div style="font-size:0.72rem;color:#475569;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.4rem;">
            Industry Intelligence
        </div>
        <h1>AI Ecosystem Dashboard</h1>
        <p style="color:#64748b;font-size:0.95rem;margin-top:0.3rem;">
            Real adoption data across GitHub, HuggingFace, and YC — updated May 2026
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="thesis-box">
    <span style="font-size:0.72rem;text-transform:uppercase;letter-spacing:0.1em;color:#7c6af7;font-weight:700;">Central Thesis</span><br><br>
    The AI tooling stack is evolving through a clear progression: single API calls → autonomous agents → orchestrated multi-agent systems.
    Each wave gets a new name, but the underlying dynamic is the same —
    <em>humans finding better ways to delegate cognitive work to AI, one abstraction layer at a time.</em>
    </div>
    """, unsafe_allow_html=True)

    df_repos = load_repos()
    df_hf    = load_hf_top()
    df_yc    = load_yc()

    if df_repos.empty:
        no_data()
    else:
        # KPIs
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("GitHub Stars", f"{df_repos['stars'].sum():,.0f}")
        c2.metric("Total Forks", f"{df_repos['forks'].sum():,.0f}")
        c3.metric("Top Repo", df_repos.loc[df_repos["stars"].idxmax(), "repo"].split("/")[1])
        c4.metric("HF Downloads", f"{df_hf['downloads'].sum()/1e9:.1f}B" if not df_hf.empty else "—")
        c5.metric("YC AI Companies", len(df_yc) if not df_yc.empty else "—")

        st.markdown("---")

        col1, col2 = st.columns([3, 2])
        with col1:
            st.subheader("GitHub Stars by Repo")
            df_s = df_repos.sort_values("stars", ascending=True).copy()
            df_s["short"] = df_s["repo"].str.split("/").str[1]
            fig = px.bar(df_s, x="stars", y="short", orientation="h",
                         color="category", color_discrete_map=CATEGORY_COLORS,
                         template="plotly_dark",
                         labels={"stars": "GitHub Stars", "short": ""})
            fig.update_layout(paper_bgcolor="#0a0c14", plot_bgcolor="#0d1020",
                              height=400, margin=dict(l=10, r=20, t=10, b=30))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Stars by Category")
            cat_agg = df_repos.groupby("category")["stars"].sum().reset_index()
            fig2 = px.pie(cat_agg, names="category", values="stars",
                          color="category", color_discrete_map=CATEGORY_COLORS,
                          template="plotly_dark", hole=0.4)
            fig2.update_layout(paper_bgcolor="#0f1117", height=400,
                               margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig2, use_container_width=True)

        # Engagement quality: stars vs forks with size mapping
        st.subheader("Engagement Quality — Stars vs Forks")
        st.caption("Forks signal builders, not just observers. High fork/star ratio = becoming infrastructure.")
        df_repos["short"] = df_repos["repo"].str.split("/").str[1]
        size_col = "contributors" if "contributors" in df_repos.columns else "forks"
        fig3 = px.scatter(df_repos, x="stars", y="forks",
                          color="category", size=size_col,
                          size_max=60, color_discrete_map=CATEGORY_COLORS,
                          template="plotly_dark",
                          labels={"stars": "Stars", "forks": "Forks"},
                          hover_name="short",
                          hover_data={"stars": True, "forks": True, size_col: True})
        # Add text annotations manually with offset to avoid overlap
        import plotly.graph_objects as go_mod
        for _, row in df_repos.iterrows():
            fig3.add_annotation(
                x=row["stars"], y=row["forks"],
                text=row["short"],
                showarrow=False,
                yshift=22,
                font=dict(size=10, color="#94a3b8"),
                bgcolor="rgba(10,12,20,0.6)",
                borderpad=2,
            )
        fig3.update_layout(paper_bgcolor="#0a0c14", plot_bgcolor="#0d1020",
                           height=460, margin=dict(l=10, r=10, t=10, b=30))
        st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — GITHUB ECOSYSTEM
# ══════════════════════════════════════════════════════════════════════════════

elif page == "GitHub Ecosystem":
    st.markdown("""<div style="font-size:0.72rem;color:#475569;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.4rem;">Developer Adoption</div><h1>GitHub Ecosystem</h1>""", unsafe_allow_html=True)

    df_repos   = load_repos()
    df_commits = load_commits()
    df_stars   = load_star_history()

    if df_repos.empty:
        no_data()
        st.stop()

    cats = ["All"] + sorted(df_repos["category"].unique().tolist())
    sel_cat = st.selectbox("Filter by category", cats)
    df_f = df_repos if sel_cat == "All" else df_repos[df_repos["category"] == sel_cat]
    df_f = df_f.copy()
    df_f["short"] = df_f["repo"].str.split("/").str[1]

    # ── Repo table ────────────────────────────────────────────────────────
    st.subheader("Repo Overview")
    show = [c for c in ["short", "category", "stars", "forks", "contributors", "open_issues", "language"] if c in df_f.columns]
    st.dataframe(df_f[show].rename(columns={"short": "repo"}).sort_values("stars", ascending=False),
                 use_container_width=True, hide_index=True)

    # ── Commit activity trend ─────────────────────────────────────────────
    st.subheader("Weekly Commit Activity — Past 6 Months")
    if df_commits.empty:
        st.info("Commit data not available.")
    else:
        cutoff = pd.Timestamp.now() - pd.DateOffset(weeks=26)
        df_c = df_commits[df_commits["week_date"] >= cutoff].copy()
        cat_map = dict(zip(df_repos["repo"], df_repos["category"]))
        df_c["category"] = df_c["repo"].map(cat_map)
        if sel_cat != "All":
            df_c = df_c[df_c["category"] == sel_cat]
        agg = df_c.groupby(["week_date", "category"])["commits"].sum().reset_index()
        fig = px.line(agg, x="week_date", y="commits", color="category",
                      color_discrete_map=CATEGORY_COLORS, template="plotly_dark",
                      labels={"week_date": "Week", "commits": "Commits"})
        fig.update_layout(paper_bgcolor="#0a0c14", plot_bgcolor="#0d1020",
                          height=360, margin=dict(l=10, r=10, t=10, b=40))
        st.plotly_chart(fig, use_container_width=True)

    # ── Fork ratio ranking ────────────────────────────────────────────────
    st.subheader("Fork/Star Ratio — Build Intent Signal")
    st.caption("A high ratio = developers are actively forking to extend, not just watching.")
    df_f2 = df_repos.copy()
    df_f2["fork_ratio"] = (df_f2["forks"] / df_f2["stars"].replace(0, 1) * 100).round(2)
    df_f2["short"] = df_f2["repo"].str.split("/").str[1]
    df_f2 = df_f2.sort_values("fork_ratio", ascending=True)
    fig = px.bar(df_f2, x="fork_ratio", y="short", orientation="h",
                 color="category", color_discrete_map=CATEGORY_COLORS,
                 template="plotly_dark",
                 labels={"fork_ratio": "Fork/Star Ratio (%)", "short": ""})
    fig.update_layout(paper_bgcolor="#0a0c14", plot_bgcolor="#0d1020",
                      height=360, margin=dict(l=10, r=20, t=10, b=30))
    st.plotly_chart(fig, use_container_width=True)

    # ── Category summary ──────────────────────────────────────────────────
    st.subheader("Category Summary")
    summary_cols = {"repo": "count", "stars": "sum", "forks": "sum"}
    if "contributors" in df_repos.columns:
        summary_cols["contributors"] = "sum"
    summary = df_repos.groupby("category").agg(**{
        "repos": ("repo", "count"),
        "total_stars": ("stars", "sum"),
        "avg_stars": ("stars", "mean"),
        "total_forks": ("forks", "sum"),
    }).sort_values("total_stars", ascending=False).reset_index()
    summary["avg_stars"] = summary["avg_stars"].round(0).astype(int)
    st.dataframe(summary, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — HUGGINGFACE MODELS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "HuggingFace Models":
    st.markdown("""<div style="font-size:0.72rem;color:#475569;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.4rem;">Open-Source Momentum</div><h1>HuggingFace Models</h1>""", unsafe_allow_html=True)

    df_hf      = load_hf_top()
    df_task    = load_hf_tasks()
    df_monthly = load_hf_monthly()

    if df_hf.empty:
        no_data()
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Models Tracked", len(df_hf))
    c2.metric("Total Downloads", f"{df_hf['downloads'].sum()/1e9:.1f}B")
    c3.metric("Total Likes", f"{df_hf['likes'].sum():,}")
    top5_share = df_hf.nlargest(5, "downloads")["downloads"].sum() / df_hf["downloads"].sum()
    c4.metric("Top-5 Download Share", f"{top5_share:.0%}")

    st.markdown("---")

    # ── Top 20 by downloads ───────────────────────────────────────────────
    st.subheader("Top 20 Models by Downloads")
    top20 = df_hf.nlargest(20, "downloads").copy()
    top20["short_id"] = top20["model_id"].str.split("/").str[-1].str[:35]
    top20 = top20.sort_values("downloads", ascending=True)
    fig = px.bar(top20, x="downloads", y="short_id", orientation="h",
                 color="downloads", color_continuous_scale="Plasma",
                 template="plotly_dark",
                 labels={"downloads": "Downloads", "short_id": ""})
    fig.update_layout(paper_bgcolor="#0a0c14", plot_bgcolor="#0d1020",
                      coloraxis_showscale=False, height=520,
                      margin=dict(l=10, r=20, t=10, b=30))
    st.plotly_chart(fig, use_container_width=True)

    # ── Likes vs Downloads scatter ─────────────────────────────────────────
    st.subheader("Likes vs Downloads — Hype vs Real Adoption")
    st.caption("Models above the trend line are over-liked relative to downloads (hype). Below = quietly deployed at scale.")
    top50 = df_hf.nlargest(50, "downloads").copy()
    top50["short_id"] = top50["model_id"].str.split("/").str[-1].str[:25]
    fig2 = px.scatter(top50, x="downloads", y="likes",
                      text="short_id", color="pipeline_tag",
                      template="plotly_dark",
                      labels={"downloads": "Downloads", "likes": "Likes", "pipeline_tag": "Task"})
    fig2.update_traces(textposition="top center", textfont_size=8)
    fig2.update_layout(paper_bgcolor="#0a0c14", plot_bgcolor="#0d1020",
                       height=460, margin=dict(l=10, r=10, t=10, b=30))
    st.plotly_chart(fig2, use_container_width=True)

    col1, col2 = st.columns(2)

    # ── Downloads by task ──────────────────────────────────────────────────
    with col1:
        st.subheader("Download Volume by Task")
        st.caption("Which AI capabilities are actually deployed at scale?")
        if not df_task.empty:
            task_agg = df_task.groupby("task")["downloads"].sum().reset_index().sort_values("downloads")
            fig3 = px.bar(task_agg, x="downloads", y="task", orientation="h",
                          color="downloads", color_continuous_scale="Viridis",
                          template="plotly_dark",
                          labels={"downloads": "Total Downloads", "task": ""})
            fig3.update_layout(paper_bgcolor="#0a0c14", plot_bgcolor="#0d1020",
                               coloraxis_showscale=False, height=360,
                               margin=dict(l=10, r=20, t=10, b=30))
            st.plotly_chart(fig3, use_container_width=True)

    # ── Likes/Downloads ratio by task (hype ratio) ─────────────────────────
    with col2:
        st.subheader("Hype Ratio by Task")
        st.caption("Likes ÷ Downloads × 1000. High = talked about more than used.")
        if not df_task.empty:
            hype = df_task.groupby("task").agg(
                total_downloads=("downloads", "sum"),
                total_likes=("likes", "sum")
            ).reset_index()
            hype["hype_ratio"] = (hype["total_likes"] / hype["total_downloads"].replace(0, 1) * 1000).round(2)
            hype = hype.sort_values("hype_ratio", ascending=True)
            fig4 = px.bar(hype, x="hype_ratio", y="task", orientation="h",
                          color="hype_ratio", color_continuous_scale="RdYlGn_r",
                          template="plotly_dark",
                          labels={"hype_ratio": "Likes per 1K Downloads", "task": ""})
            fig4.update_layout(paper_bgcolor="#0a0c14", plot_bgcolor="#0d1020",
                               coloraxis_showscale=False, height=360,
                               margin=dict(l=10, r=20, t=10, b=30))
            st.plotly_chart(fig4, use_container_width=True)

    # ── Monthly model release volume ──────────────────────────────────────
    if not df_monthly.empty:
        st.subheader("Monthly Model Release Volume by Task")
        st.caption("How many new models are being published each month, and in which categories?")
        df_m = df_monthly.copy()
        # drop unknown and very recent partial month
        df_m = df_m[df_m["pipeline_tag"] != "unknown"]
        df_m = df_m[df_m["pipeline_tag"].notna()]
        recent = sorted(df_m["month"].unique())[-12:]
        df_m = df_m[df_m["month"].isin(recent)]
        top_tasks = df_m.groupby("pipeline_tag")["model_count"].sum().nlargest(8).index
        df_m = df_m[df_m["pipeline_tag"].isin(top_tasks)]
        # convert month string to proper datetime for clean x-axis
        df_m["month_dt"] = pd.to_datetime(df_m["month"])
        fig5 = px.bar(df_m, x="month_dt", y="model_count", color="pipeline_tag",
                      barmode="stack", template="plotly_dark",
                      labels={"month_dt": "Month", "model_count": "New Models", "pipeline_tag": "Task"})
        fig5.update_xaxes(dtick="M1", tickformat="%b %Y")
        fig5.update_layout(paper_bgcolor="#0a0c14", plot_bgcolor="#0d1020",
                           height=380, margin=dict(l=10, r=10, t=10, b=40))
        st.plotly_chart(fig5, use_container_width=True)

    with st.expander("Raw data — top 200 models"):
        show_cols = [c for c in ["model_id", "author", "pipeline_tag", "downloads", "likes"] if c in df_hf.columns]
        st.dataframe(df_hf[show_cols].sort_values("downloads", ascending=False),
                     use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — YC AI STARTUPS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "YC AI Startups":
    st.markdown("""<div style="font-size:0.72rem;color:#475569;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.4rem;">Startup Ecosystem</div><h1>YC AI Startups</h1>""", unsafe_allow_html=True)

    df_yc = load_yc()

    if df_yc.empty:
        no_data()
        st.stop()

    # Classify into sectors based on tags/industries/description
    def classify_sector(row):
        text = " ".join([
            str(row.get("one_liner", "")),
            str(row.get("tags", "")),
            str(row.get("industries", "")),
        ]).lower()
        if any(k in text for k in ["llm", "foundation model", "language model", "gpt", "claude"]):
            return "LLM / Foundation Model"
        elif any(k in text for k in ["agent", "automat", "workflow", "copilot", "assistant"]):
            return "Agent / Automation"
        elif any(k in text for k in ["developer", "devtool", "api", "sdk", "infra", "platform"]):
            return "Dev Tools"
        elif any(k in text for k in ["data", "analytic", "insight", "bi ", "dashboard"]):
            return "Data / Analytics"
        elif any(k in text for k in ["health", "legal", "finance", "education", "sales", "hr", "recruit"]):
            return "Vertical AI"
        elif any(k in text for k in ["cloud", "compute", "gpu", "inference", "deploy"]):
            return "Infrastructure"
        else:
            return "Other"

    df_yc["sector"] = df_yc.apply(classify_sector, axis=1)

    c1, c2, c3 = st.columns(3)
    c1.metric("YC AI Companies", len(df_yc))
    c2.metric("Batches Covered", df_yc["batch"].nunique())
    c3.metric("Sectors", df_yc["sector"].nunique())

    st.markdown("---")

    col1, col2 = st.columns(2)

    # ── Companies per batch ────────────────────────────────────────────────
    with col1:
        st.subheader("AI Companies per YC Batch")
        batch_counts = df_yc.groupby("batch").size().reset_index(name="count")
        batch_counts = batch_counts.sort_values("batch")
        fig = px.bar(batch_counts, x="batch", y="count",
                     color="count", color_continuous_scale="Purples",
                     template="plotly_dark",
                     labels={"batch": "Batch", "count": "Companies"})
        fig.update_layout(paper_bgcolor="#0a0c14", plot_bgcolor="#0d1020",
                          coloraxis_showscale=False, height=360,
                          margin=dict(l=10, r=10, t=10, b=30))
        st.plotly_chart(fig, use_container_width=True)

    # ── Sector breakdown ───────────────────────────────────────────────────
    with col2:
        st.subheader("Sector Distribution")
        sector_counts = df_yc.groupby("sector").size().reset_index(name="count")
        fig2 = px.pie(sector_counts, names="sector", values="count",
                      color="sector", color_discrete_map=SECTOR_COLORS,
                      template="plotly_dark", hole=0.4)
        fig2.update_layout(paper_bgcolor="#0f1117", height=360,
                           margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    # ── Sector × Batch heatmap ─────────────────────────────────────────────
    st.subheader("Sector Growth Over Batches")
    st.caption("How has the composition of AI startups shifted across YC batches?")
    pivot = df_yc.groupby(["batch", "sector"]).size().reset_index(name="count")
    pivot_wide = pivot.pivot(index="sector", columns="batch", values="count").fillna(0)
    fig3 = px.imshow(pivot_wide, color_continuous_scale="Purples",
                     template="plotly_dark",
                     labels={"color": "Companies"})
    fig3.update_layout(paper_bgcolor="#0f1117", height=400,
                       margin=dict(l=10, r=10, t=10, b=30))
    st.plotly_chart(fig3, use_container_width=True)

    # ── Geographic distribution map ────────────────────────────────────────
    st.subheader("Geographic Distribution")
    st.caption("Where are YC AI companies headquartered?")

    REGION_TO_COUNTRY = {
        "USA": "United States", "US": "United States",
        "UK": "United Kingdom", "Canada": "Canada",
        "Germany": "Germany", "France": "France",
        "India": "India", "China": "China",
        "Singapore": "Singapore", "Israel": "Israel",
        "Australia": "Australia", "Brazil": "Brazil",
        "Southeast Asia": "Singapore",
    }

    df_geo = df_yc.copy()
    df_geo["country"] = df_geo["region"].map(REGION_TO_COUNTRY).fillna("United States")
    country_counts = df_geo.groupby("country").size().reset_index(name="count")

    fig_map = px.choropleth(
        country_counts, locations="country", locationmode="country names",
        color="count", color_continuous_scale="Purples",
        template="plotly_dark",
        labels={"count": "Companies", "country": "Country"},
    )
    fig_map.update_layout(
        paper_bgcolor="#0a0c14", geo_bgcolor="#0a0c14",
        geo=dict(showframe=False, showcoastlines=True,
                 coastlinecolor="#1e2130", landcolor="#0f1117",
                 showocean=True, oceancolor="#0a0c14",
                 showlakes=False),
        coloraxis_showscale=True,
        height=420, margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig_map, use_container_width=True)

    # ── Company table ──────────────────────────────────────────────────────
    st.subheader("Company Directory")
    sector_filter = st.selectbox("Filter by sector", ["All"] + sorted(df_yc["sector"].unique()))
    batch_filter  = st.selectbox("Filter by batch",  ["All"] + sorted(df_yc["batch"].unique(), reverse=True))

    df_show = df_yc.copy()
    if sector_filter != "All":
        df_show = df_show[df_show["sector"] == sector_filter]
    if batch_filter != "All":
        df_show = df_show[df_show["batch"] == batch_filter]

    show_cols = [c for c in ["name", "batch", "sector", "one_liner", "website"] if c in df_show.columns]
    st.dataframe(df_show[show_cols].sort_values(["batch", "name"], ascending=[False, True]),
                 use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — STRATEGIC SIGNALS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Strategic Signals":
    st.markdown("""
    <div style="font-size:0.72rem;color:#475569;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.4rem;">Analyst-Grade Intelligence</div>
    <h1>Strategic Signals</h1>
    <p style="color:#475569;font-size:0.85rem;margin-top:0.2rem;">
        Derived from real adoption data — GitHub, HuggingFace, YC. Updated each data refresh.
    </p>
    """, unsafe_allow_html=True)

    df_repos = load_repos()
    df_hf    = load_hf_top()
    df_task  = load_hf_tasks()
    df_yc    = load_yc()

    signals = []

    # Signal 1: Single repo vs entire category — real insight
    if not df_repos.empty:
        cat_stars  = df_repos.groupby("category")["stars"].sum().sort_values(ascending=False)
        top_cat    = cat_stars.index[0]
        top_stars  = int(cat_stars.iloc[0])

        # Find the single top repo
        top_repo_row  = df_repos.loc[df_repos["stars"].idxmax()]
        top_repo_name = top_repo_row["repo"].split("/")[1]
        top_repo_cat  = top_repo_row["category"]
        top_repo_stars = int(top_repo_row["stars"])

        # Compare single repo vs second-place category
        second_cat   = cat_stars.index[1] if len(cat_stars) > 1 else ""
        second_stars = int(cat_stars.iloc[1]) if len(cat_stars) > 1 else 0

        signals.append({
            "label": "Single Repo Dominance",
            "signal": f"{top_repo_name} ({top_repo_cat}) alone has {top_repo_stars:,} stars — more than the entire {second_cat} category ({second_stars:,} combined).",
            "pattern": "When one repo outperforms an entire category, it signals a winner-takes-most dynamic at that stack layer.",
            "implication": f"Developers are consolidating around {top_repo_name} as the default solution. Adjacent tools in the same layer face a distribution wall.",
            "watch": f"Whether {second_cat} frameworks collectively close the gap as capability parity increases.",
        })

    # Signal 2: Fork ratio = build intent
    if not df_repos.empty:
        df_repos2 = df_repos.copy()
        df_repos2["fork_ratio"] = df_repos2["forks"] / df_repos2["stars"].replace(0, 1)
        top_fork = df_repos2.loc[df_repos2["fork_ratio"].idxmax()]
        signals.append({
            "label": "Highest Build Intent",
            "signal": f"{top_fork['repo'].split('/')[1]} has the highest fork/star ratio ({top_fork['fork_ratio']:.1%}).",
            "pattern": "Forks signal intent to build on top of, not just observe. A high ratio means the repo is becoming infrastructure.",
            "implication": "This repo is the most actively extended — downstream projects are compounding on top of it.",
            "watch": "Contributor count growth proportional to fork rate.",
        })

    # Signal 3: HuggingFace concentration
    if not df_hf.empty:
        top5_share = df_hf.nlargest(5, "downloads")["downloads"].sum() / df_hf["downloads"].sum()
        signals.append({
            "label": "Open-Source Winner-Takes-Most",
            "signal": f"Top 5 HuggingFace models account for {top5_share:.0%} of downloads across the top 200.",
            "pattern": "The open-source model ecosystem has a power-law distribution. A handful of models dominate production deployments.",
            "implication": "Startups building on non-top-5 models face serious distribution headwinds. The 'default stack' is solidifying fast.",
            "watch": "Whether any new entrant breaks into the top 5, or if the list has calcified.",
        })

    # Signal 4: Hype vs adoption (likes/downloads)
    if not df_task.empty:
        hype = df_task.groupby("task").agg(
            dl=("downloads", "sum"), lk=("likes", "sum")
        ).reset_index()
        hype["hype_ratio"] = hype["lk"] / hype["dl"].replace(0, 1) * 1000
        most_hyped   = hype.loc[hype["hype_ratio"].idxmax(), "task"]
        most_adopted = hype.loc[hype["dl"].idxmax(), "task"]
        signals.append({
            "label": "Hype ≠ Adoption",
            "signal": f"'{most_hyped}' has the highest hype ratio. '{most_adopted}' has the highest real download volume.",
            "pattern": "Likes measure social interest; downloads measure production use. The gap between the two reveals which capabilities are talked about vs. actually deployed.",
            "implication": "Strategy decisions should weight download volume over media narrative. The quietly-deployed capabilities are where the real infrastructure is forming.",
            "watch": "Whether hype-heavy categories convert to download growth within 2-3 quarters.",
        })

    # Signal 5: YC AI batch acceleration
    if not df_yc.empty:
        batch_counts = df_yc.groupby("batch").size()
        if len(batch_counts) >= 2:
            recent_batches = sorted(batch_counts.index)[-2:]
            b1, b2 = recent_batches
            growth = (batch_counts[b2] - batch_counts[b1]) / max(batch_counts[b1], 1) * 100
            signals.append({
                "label": "YC AI Acceleration",
                "signal": f"YC AI companies grew {growth:+.0f}% from {b1} to {b2}.",
                "pattern": "YC batch composition is a leading indicator of where early-stage capital and founder attention is flowing.",
                "implication": "The sector concentration within recent batches reveals which AI application layers are attracting the most founder bets.",
                "watch": "Which sectors are gaining share in W25/S25 vs. prior batches.",
            })

    # ── Hand-written analyst perspective (pinned at top) ──────────────────
    st.markdown("""
    <div class="signal-card" style="border-color:#7c6af7;border-width:1.5px;">
        <div class="signal-label" style="color:#a78bfa;">✍ ANALYST PERSPECTIVE</div>
        <p style="margin:.4rem 0 .3rem;font-size:1rem;color:#e2e8f0">
            <b>Every AI "paradigm shift" is the same underlying story told with a new name.</b>
        </p>
        <p style="margin:.2rem 0;font-size:.88rem;color:#94a3b8">
            Agent, OpenClaw, Harness, Skill — each wave arrives as a breakthrough framing, but the mechanics are the same:
            a model receives context, takes an action, hands off to the next step.
            What's actually changing is not the concept but the <em>abstraction quality</em> —
            how cleanly developers can express delegation to AI without managing the plumbing themselves.
        </p>
        <p style="margin:.2rem 0;font-size:.88rem;color:#94a3b8">
            The implication for strategy: don't invest attention in tracking concept names.
            Track instead where the <em>abstraction layer is getting thinner</em> —
            that's where the real capability compounding is happening.
        </p>
        <p style="margin:.2rem 0 0;font-size:.85rem;color:#64748b">
            <b>Watch:</b> Which frameworks are reducing lines-of-code per capability unit. That's the real momentum signal.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)

    # Render data-derived signals
    for s in signals:
        st.markdown(f"""
        <div class="signal-card">
            <div class="signal-label">⚡ {s['label']}</div>
            <p style="margin:.4rem 0 .3rem;font-size:1rem;color:#e2e8f0"><b>{s['signal']}</b></p>
            <p style="margin:.2rem 0;font-size:.88rem;color:#94a3b8"><b>Pattern:</b> {s['pattern']}</p>
            <p style="margin:.2rem 0;font-size:.88rem;color:#94a3b8"><b>Implication:</b> {s['implication']}</p>
            <p style="margin:.2rem 0 0;font-size:.85rem;color:#64748b"><b>Watch:</b> {s['watch']}</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Central Thesis")
    st.markdown("""
    <div class="thesis-box">
    The AI tooling stack is evolving through a clear progression: single API calls → autonomous agents → orchestrated multi-agent systems.<br><br>
    Each wave gets a new name (Agent, OpenClaw, Harness, Skill), but the underlying dynamic is the same —
    <em>humans are finding better ways to delegate cognitive work to AI, one abstraction layer at a time.</em><br><br>
    The key analytical question is not "which concept will win" but "which layer of the stack is attracting the most real developer adoption,
    and is that adoption durable (forks, contributors, downloads) or superficial (stars, social buzz)."
    </div>
    """, unsafe_allow_html=True)

    st.caption("To refresh signals: re-run `python scripts/collect_data.py`")
