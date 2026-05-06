# AI Industry Intelligence Dashboard

An analyst-grade intelligence system tracking the AI ecosystem — GitHub tooling adoption, open-source model momentum, and YC startup trends.

**Not a homework project. A live intelligence system that asks: which parts of the AI stack are seeing real adoption, and which are just noise?**

---

## Central Thesis

> The AI tooling stack is evolving through a clear progression: single API calls → autonomous agents → orchestrated multi-agent systems. Each wave gets a new name (Agent, OpenClaw, Harness, Skill), but the underlying dynamic is the same — humans finding better ways to delegate cognitive work to AI, one abstraction layer at a time.
>
> Every new "paradigm" is the same story retold. What actually changes is abstraction quality — how cleanly developers can express delegation to AI without managing the plumbing. Track that, not the concept names.

---

## What It Tracks

| Layer | Data Source | Key Questions |
|-------|-------------|---------------|
| GitHub Tooling | GitHub API | Which frameworks are winning developer mindshare? Fork/star ratios as build-intent signals. Commit velocity as momentum proxy. |
| Open-Source Models | HuggingFace API | Which capabilities are actually deployed at scale vs. just talked about? Hype ratio = likes ÷ downloads. |
| Startup Ecosystem | YC Company Database | How is early-stage capital concentrating across AI sectors? How has batch composition shifted? |
| Strategic Signals | Derived | Analyst-grade observations combining all three layers. |

---

## Dashboard Pages

| Page | What it shows |
|------|---------------|
| Overview | KPIs + stars by repo/category + engagement scatter |
| GitHub Ecosystem | Commit activity, fork/star ratios, category breakdown |
| HuggingFace Models | Top models, hype vs adoption scatter, task download volume, monthly release trends |
| YC AI Startups | Batch trends, sector distribution, geographic map, company directory |
| Strategic Signals | Hand-written analyst perspective + data-derived signals |

---

## Setup

### 1. Install dependencies

```bash
cd ai-intelligence-dashboard
pip install -r requirements.txt
```

### 2. Set GitHub token

Generate at: [github.com/settings/tokens](https://github.com/settings/tokens) (only needs `public_repo`)

```bash
export GITHUB_TOKEN="your_token_here"
```

Add to `~/.zshrc` to make permanent.

### 3. Collect data

```bash
python scripts/collect_data.py      # GitHub + HuggingFace (~3 min)
python scripts/generate_yc_data.py  # YC company dataset
```

### 4. Run dashboard

```bash
streamlit run dashboard/app.py
```

Opens at <http://localhost:8501>

---

## Project Structure

```text
ai-intelligence-dashboard/
├── .streamlit/
│   └── config.toml           # Dark theme config
├── data/
│   ├── raw/                  # API data (CSV)
│   └── processed/            # Charts + summaries
├── scripts/
│   ├── collect_data.py       # GitHub + HuggingFace data pipeline
│   ├── generate_yc_data.py   # YC AI company dataset
│   └── analyze.py            # Static chart generation
├── dashboard/
│   └── app.py                # Streamlit dashboard (5 pages)
├── requirements.txt
└── README.md
```

---

## Tech Stack

- **Python** — data collection, cleaning, analysis
- **pandas** — aggregation and transformation
- **Plotly** — interactive charts
- **Streamlit** — dashboard framework
- **GitHub API** — repo stats, commit activity
- **HuggingFace API** — model downloads, task trends
- **YC public data** — startup ecosystem mapping

---

## Refreshing Data

Re-run `python scripts/collect_data.py` to pull fresh data. Dashboard updates on next page load.
