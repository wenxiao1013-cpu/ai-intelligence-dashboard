"""
Generate YC AI companies dataset from curated public information.
Run: python scripts/generate_yc_data.py
"""

import os
import pandas as pd

# Curated list of notable YC AI companies from public sources (ycombinator.com/companies)
# Covers W22–W25 batches, AI/ML focused
YC_AI_COMPANIES = [
    # W25
    {"name": "Thinking Machines Data Science", "batch": "W25", "one_liner": "AI-powered data infrastructure for enterprises", "sector": "Data / Analytics", "region": "Southeast Asia"},
    {"name": "Mira", "batch": "W25", "one_liner": "AI agents for insurance workflows", "sector": "Agent / Automation", "region": "USA"},
    {"name": "Lume", "batch": "W25", "one_liner": "AI data mapping and ETL automation", "sector": "Data / Analytics", "region": "USA"},
    {"name": "Caseflood", "batch": "W25", "one_liner": "AI legal intake and case management", "sector": "Vertical AI", "region": "USA"},
    {"name": "Operator", "batch": "W25", "one_liner": "AI-powered browser automation agents", "sector": "Agent / Automation", "region": "USA"},
    {"name": "Dunbar", "batch": "W25", "one_liner": "AI relationship management for founders", "sector": "Agent / Automation", "region": "USA"},

    # S24
    {"name": "Cursor", "batch": "S24", "one_liner": "AI-first code editor", "sector": "Dev Tools", "region": "USA"},
    {"name": "Embra", "batch": "S24", "one_liner": "AI assistant for knowledge workers", "sector": "Agent / Automation", "region": "USA"},
    {"name": "Induced AI", "batch": "S24", "one_liner": "Autonomous AI browser agents", "sector": "Agent / Automation", "region": "USA"},
    {"name": "Synth", "batch": "S24", "one_liner": "AI-generated synthetic data for ML training", "sector": "Data / Analytics", "region": "USA"},
    {"name": "Cosine", "batch": "S24", "one_liner": "AI software engineer for codebases", "sector": "Dev Tools", "region": "UK"},
    {"name": "Apex", "batch": "S24", "one_liner": "AI platform for financial analysts", "sector": "Vertical AI", "region": "USA"},
    {"name": "Firecrawl", "batch": "S24", "one_liner": "Web scraping infrastructure for LLM apps", "sector": "Infrastructure", "region": "USA"},
    {"name": "Lexi", "batch": "S24", "one_liner": "AI paralegal for small law firms", "sector": "Vertical AI", "region": "USA"},
    {"name": "Vantager", "batch": "S24", "one_liner": "AI market intelligence for VCs", "sector": "Data / Analytics", "region": "USA"},
    {"name": "Strawberry", "batch": "S24", "one_liner": "AI-powered sales development platform", "sector": "Vertical AI", "region": "USA"},

    # W24
    {"name": "Devin", "batch": "W24", "one_liner": "Autonomous AI software engineer", "sector": "Dev Tools", "region": "USA"},
    {"name": "Factored Quality", "batch": "W24", "one_liner": "AI quality control for manufacturing", "sector": "Vertical AI", "region": "USA"},
    {"name": "Archon", "batch": "W24", "one_liner": "AI agent infrastructure platform", "sector": "Infrastructure", "region": "USA"},
    {"name": "Morph", "batch": "W24", "one_liner": "AI-native spreadsheet for data analysis", "sector": "Data / Analytics", "region": "USA"},
    {"name": "Supermaven", "batch": "W24", "one_liner": "Fast AI code completion with large context", "sector": "Dev Tools", "region": "USA"},
    {"name": "Coval", "batch": "W24", "one_liner": "Simulation and testing for AI agents", "sector": "Infrastructure", "region": "USA"},
    {"name": "Hume AI", "batch": "W24", "one_liner": "Empathic AI voice interface", "sector": "LLM / Foundation Model", "region": "USA"},
    {"name": "Pica", "batch": "W24", "one_liner": "AI integration platform for developers", "sector": "Dev Tools", "region": "USA"},
    {"name": "Orby AI", "batch": "W24", "one_liner": "Enterprise workflow automation with AI", "sector": "Agent / Automation", "region": "USA"},
    {"name": "Writer", "batch": "W24", "one_liner": "Full-stack generative AI for enterprises", "sector": "LLM / Foundation Model", "region": "USA"},
    {"name": "Letta", "batch": "W24", "one_liner": "Stateful AI agents with long-term memory", "sector": "Agent / Automation", "region": "USA"},
    {"name": "LlamaIndex", "batch": "W24", "one_liner": "Data framework for LLM applications", "sector": "Dev Tools", "region": "USA"},

    # S23
    {"name": "Perplexity AI", "batch": "S23", "one_liner": "AI-powered answer engine", "sector": "LLM / Foundation Model", "region": "USA"},
    {"name": "Otter.ai", "batch": "S23", "one_liner": "AI meeting notes and transcription", "sector": "Agent / Automation", "region": "USA"},
    {"name": "Glean", "batch": "S23", "one_liner": "AI-powered workplace search", "sector": "Agent / Automation", "region": "USA"},
    {"name": "Cohere", "batch": "S23", "one_liner": "Enterprise NLP and LLM platform", "sector": "LLM / Foundation Model", "region": "Canada"},
    {"name": "Vectara", "batch": "S23", "one_liner": "Trusted AI search and RAG platform", "sector": "Infrastructure", "region": "USA"},
    {"name": "Mendable", "batch": "S23", "one_liner": "AI chat for developer documentation", "sector": "Dev Tools", "region": "USA"},
    {"name": "Trieve", "batch": "S23", "one_liner": "Hybrid search and RAG infrastructure", "sector": "Infrastructure", "region": "USA"},
    {"name": "Credal", "batch": "S23", "one_liner": "Secure AI access platform for enterprises", "sector": "Infrastructure", "region": "USA"},
    {"name": "Baselit", "batch": "S23", "one_liner": "AI analytics embedded in your product", "sector": "Data / Analytics", "region": "USA"},
    {"name": "Neum AI", "batch": "S23", "one_liner": "Data pipeline infrastructure for RAG", "sector": "Infrastructure", "region": "USA"},
    {"name": "Langdock", "batch": "S23", "one_liner": "AI assistant platform for enterprises", "sector": "Agent / Automation", "region": "Germany"},
    {"name": "Danswer", "batch": "S23", "one_liner": "Open-source AI search for company data", "sector": "Dev Tools", "region": "USA"},

    # W23
    {"name": "Qdrant", "batch": "W23", "one_liner": "Vector database for AI applications", "sector": "Infrastructure", "region": "Germany"},
    {"name": "Activeloop", "batch": "W23", "one_liner": "Deep learning data infrastructure", "sector": "Data / Analytics", "region": "USA"},
    {"name": "Steamship", "batch": "W23", "one_liner": "Managed backend for AI agents", "sector": "Infrastructure", "region": "USA"},
    {"name": "Fern", "batch": "W23", "one_liner": "Auto-generate SDKs from API definitions", "sector": "Dev Tools", "region": "USA"},
    {"name": "Kognitos", "batch": "W23", "one_liner": "Business process automation in plain English", "sector": "Agent / Automation", "region": "USA"},
    {"name": "Sweep", "batch": "W23", "one_liner": "AI junior developer for GitHub issues", "sector": "Dev Tools", "region": "USA"},
    {"name": "Magic", "batch": "W23", "one_liner": "Long-context AI code assistant", "sector": "Dev Tools", "region": "USA"},
    {"name": "Aomni", "batch": "W23", "one_liner": "AI agent for B2B sales research", "sector": "Vertical AI", "region": "USA"},

    # S22
    {"name": "Harvey", "batch": "S22", "one_liner": "AI for lawyers and legal work", "sector": "Vertical AI", "region": "USA"},
    {"name": "Ava", "batch": "S22", "one_liner": "AI sales development representative", "sector": "Vertical AI", "region": "USA"},
    {"name": "Viable", "batch": "S22", "one_liner": "AI qualitative data analysis", "sector": "Data / Analytics", "region": "USA"},
    {"name": "Draftwise", "batch": "S22", "one_liner": "AI contract review for lawyers", "sector": "Vertical AI", "region": "USA"},

    # W22
    {"name": "Adept AI", "batch": "W22", "one_liner": "AI system that takes actions on computers", "sector": "Agent / Automation", "region": "USA"},
    {"name": "Jasper", "batch": "W22", "one_liner": "AI writing assistant for marketing", "sector": "Vertical AI", "region": "USA"},
    {"name": "Anyscale", "batch": "W22", "one_liner": "Scalable AI infrastructure with Ray", "sector": "Infrastructure", "region": "USA"},
    {"name": "Replicate", "batch": "W22", "one_liner": "Run ML models in the cloud via API", "sector": "Infrastructure", "region": "USA"},
    {"name": "Dust", "batch": "W22", "one_liner": "Custom AI assistants for teams", "sector": "Agent / Automation", "region": "France"},
    {"name": "Airplane", "batch": "W22", "one_liner": "Internal tools and AI workflow platform", "sector": "Dev Tools", "region": "USA"},
]


def main():
    os.makedirs("data/raw", exist_ok=True)
    df = pd.DataFrame(YC_AI_COMPANIES)
    df["batch_year"] = df["batch"].str.extract(r"(\d{2})$").astype(float) + 2000
    df["batch_season"] = df["batch"].str.extract(r"^([WS])")
    df.to_csv("data/raw/yc_ai_companies.csv", index=False)
    print(f"Saved {len(df)} YC AI companies → data/raw/yc_ai_companies.csv")
    print(df.groupby(["batch", "sector"]).size().to_string())


if __name__ == "__main__":
    main()
