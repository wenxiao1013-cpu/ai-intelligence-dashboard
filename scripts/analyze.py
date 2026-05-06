"""
Analysis + chart generation script.
Run AFTER collect_data.py.
Run: python scripts/analyze.py
Outputs PNG charts to data/processed/
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor":   "#0f1117",
    "axes.edgecolor":   "#333",
    "axes.labelcolor":  "#ccc",
    "xtick.color":      "#ccc",
    "ytick.color":      "#ccc",
    "text.color":       "#eee",
    "grid.color":       "#222",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "sans-serif",
})

CATEGORY_COLORS = {
    "Orchestration":    "#7c6af7",
    "Multi-Agent":      "#f97316",
    "API SDK":          "#22d3ee",
    "Infra":            "#4ade80",
    "Local Inference":  "#facc15",
}


def fmt_k(x, _):
    return f"{x/1000:.0f}k" if x >= 1000 else str(int(x))


def chart_stars_by_category(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 6))
    df_sorted = df.sort_values("stars", ascending=True)
    colors = [CATEGORY_COLORS.get(c, "#888") for c in df_sorted["category"]]
    bars = ax.barh(df_sorted["repo"].str.split("/").str[1], df_sorted["stars"], color=colors)

    for bar, val in zip(bars, df_sorted["stars"]):
        ax.text(bar.get_width() + 500, bar.get_y() + bar.get_height() / 2,
                f"{val:,}", va="center", fontsize=9, color="#aaa")

    ax.xaxis.set_major_formatter(FuncFormatter(fmt_k))
    ax.set_xlabel("GitHub Stars")
    ax.set_title("AI Tooling Ecosystem — GitHub Stars by Repo", fontsize=14, pad=16)
    ax.grid(axis="x")

    # legend
    from matplotlib.patches import Patch
    legend = [Patch(color=c, label=l) for l, c in CATEGORY_COLORS.items()]
    ax.legend(handles=legend, loc="lower right", framealpha=0.2, fontsize=9)

    plt.tight_layout()
    plt.savefig("data/processed/chart_stars.png", dpi=150)
    plt.close()
    print("  Saved chart_stars.png")


def chart_commit_activity(df_commits: pd.DataFrame, df_repos: pd.DataFrame):
    if df_commits.empty:
        print("  [skip] No commit data")
        return

    df = df_commits.copy()
    df["week_date"] = pd.to_datetime(df["week_date"])
    df = df[df["week_date"] >= pd.Timestamp.now() - pd.DateOffset(weeks=26)]

    # map repo → category
    cat_map = dict(zip(df_repos["repo"], df_repos["category"]))
    df["category"] = df["repo"].map(cat_map)

    # aggregate by category + week
    agg = df.groupby(["category", "week_date"])["commits"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(13, 6))
    for cat, grp in agg.groupby("category"):
        grp = grp.sort_values("week_date")
        ax.plot(grp["week_date"], grp["commits"],
                label=cat, color=CATEGORY_COLORS.get(cat, "#888"),
                linewidth=2, marker="o", markersize=3)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    plt.xticks(rotation=30, ha="right")
    ax.set_ylabel("Weekly Commits")
    ax.set_title("Commit Activity by Category — Past 6 Months", fontsize=14, pad=16)
    ax.legend(framealpha=0.2, fontsize=9)
    ax.grid(axis="y")
    plt.tight_layout()
    plt.savefig("data/processed/chart_commit_activity.png", dpi=150)
    plt.close()
    print("  Saved chart_commit_activity.png")


def chart_hf_top_models(df: pd.DataFrame):
    top = df.nlargest(20, "downloads").copy()
    top["short_id"] = top["model_id"].str.split("/").str[-1].str[:30]
    top = top.sort_values("downloads", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.plasma([i / len(top) for i in range(len(top))])  # type: ignore
    bars = ax.barh(top["short_id"], top["downloads"], color=colors)

    for bar, val in zip(bars, top["downloads"]):
        ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
                f"{val/1e6:.1f}M", va="center", fontsize=8, color="#aaa")

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e6:.0f}M"))
    ax.set_xlabel("Downloads")
    ax.set_title("HuggingFace — Top 20 Models by Downloads", fontsize=14, pad=16)
    ax.grid(axis="x")
    plt.tight_layout()
    plt.savefig("data/processed/chart_hf_top_models.png", dpi=150)
    plt.close()
    print("  Saved chart_hf_top_models.png")


def chart_hf_by_task(df: pd.DataFrame):
    agg = df.groupby("task")["downloads"].sum().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis([i / len(agg) for i in range(len(agg))])  # type: ignore
    bars = ax.barh(agg.index, agg.values, color=colors)

    for bar, val in zip(bars, agg.values):
        ax.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
                f"{val/1e9:.1f}B", va="center", fontsize=9, color="#aaa")

    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1e9:.0f}B"))
    ax.set_xlabel("Total Downloads")
    ax.set_title("HuggingFace — Download Volume by Task Type", fontsize=14, pad=16)
    ax.grid(axis="x")
    plt.tight_layout()
    plt.savefig("data/processed/chart_hf_by_task.png", dpi=150)
    plt.close()
    print("  Saved chart_hf_by_task.png")


def chart_stars_vs_forks(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 7))

    for _, row in df.iterrows():
        color = CATEGORY_COLORS.get(row["category"], "#888")
        ax.scatter(row["stars"], row["forks"], s=120, color=color, zorder=3)
        short = row["repo"].split("/")[1]
        ax.annotate(short, (row["stars"], row["forks"]),
                    textcoords="offset points", xytext=(6, 4),
                    fontsize=8, color="#ccc")

    ax.xaxis.set_major_formatter(FuncFormatter(fmt_k))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_k))
    ax.set_xlabel("Stars")
    ax.set_ylabel("Forks")
    ax.set_title("Stars vs Forks — Engagement Quality Signal", fontsize=14, pad=16)
    ax.grid(True)

    from matplotlib.patches import Patch
    legend = [Patch(color=c, label=l) for l, c in CATEGORY_COLORS.items()]
    ax.legend(handles=legend, framealpha=0.2, fontsize=9)

    plt.tight_layout()
    plt.savefig("data/processed/chart_stars_vs_forks.png", dpi=150)
    plt.close()
    print("  Saved chart_stars_vs_forks.png")


def main():
    os.makedirs("data/processed", exist_ok=True)

    print("Loading data...")
    df_repos   = pd.read_csv("data/raw/github_repos.csv")
    df_commits = pd.read_csv("data/raw/github_commits.csv") if os.path.exists("data/raw/github_commits.csv") else pd.DataFrame()
    df_hf      = pd.read_csv("data/raw/hf_top_models.csv")
    df_hf_task = pd.read_csv("data/raw/hf_by_task.csv")

    print("\nGenerating charts...")
    chart_stars_by_category(df_repos)
    chart_commit_activity(df_commits, df_repos)
    chart_hf_top_models(df_hf)
    chart_hf_by_task(df_hf_task)
    chart_stars_vs_forks(df_repos)

    # ── Quick SQL-style summary using pandas (intro to aggregation logic) ──
    print("\n── Repo summary by category ──")
    summary = df_repos.groupby("category").agg(
        repo_count=("repo", "count"),
        total_stars=("stars", "sum"),
        avg_stars=("stars", "mean"),
        total_forks=("forks", "sum"),
    ).sort_values("total_stars", ascending=False)
    print(summary.to_string())
    summary.to_csv("data/processed/summary_by_category.csv")

    print("\nDone. Charts saved to data/processed/")


if __name__ == "__main__":
    main()
