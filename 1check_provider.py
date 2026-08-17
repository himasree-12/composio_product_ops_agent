# agent/research_agent.py
import os
import re
import json
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from agents import Agent, Runner, function_tool
import pandas as pd

load_dotenv('.env', override=True)

# ---------- Custom Web Research Tool ----------
@function_tool
def fetch_website_content(url: str) -> str:
    """Fetch and extract text content from a given URL."""
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        resp = requests.get(url, timeout=10, headers=headers)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, 'html.parser')
        # Remove script, style, nav, footer
        for tag in soup(['script', 'style', 'nav', 'footer', 'header']):
            tag.decompose()
        text = soup.get_text(separator=' ', strip=True)
        # Truncate to avoid token limits
        return text[:8000]
    except Exception as e:
        return f"Error fetching {url}: {str(e)}"

@function_tool
def search_documentation(app_name: str, website: str) -> str:
    """Attempt to find developer documentation for the app."""
    # Try common documentation paths
    common_paths = ['/docs', '/documentation', '/developers', '/api', '/developer']
    for path in common_paths:
        try:
            url = website.rstrip('/') + path
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                return f"Found documentation at {url}\n" + fetch_website_content(url)
        except:
            pass
    return f"No obvious documentation found for {app_name} at {website}."

# ---------- Create the Agent ----------
research_agent = Agent(
    name="Product Ops Research Agent",
    instructions="""
You are an AI Product Operations researcher. Your task is to analyze a software application and output a structured report.

Given the app name, category, and website, you should:
1. Use the `fetch_website_content` tool to read the main website.
2. Use the `search_documentation` tool to find developer docs.
3. Based on the content, answer these fields:

APP: [app name]
CATEGORY: [category]
WHAT_IT_DOES: one sentence summary
AUTH_METHODS: OAuth2 / API key / Basic / Bearer token / Other / Unknown
SELF_SERVE_OR_GATED: Self-serve / Trial / Paid / Admin approval / Partnership / Contact sales / Unknown
API_SURFACE: REST / GraphQL / SDK / Webhooks / etc.
API_BREADTH: Narrow / Medium / Broad / Unknown
MCP: Existing MCP / No MCP found / Unknown
BUILDABILITY: Easy / Possible / Difficult / Blocked
MAIN_BLOCKER: main blocker or None
EVIDENCE: list of URLs
CONFIDENCE: High / Medium / Low
RESEARCH_NOTES: brief explanation

**Rules:**
- Never invent information. If you can't find it, say "Unknown".
- Cite exact URLs from documentation when possible.
- Base your answers on the content you retrieve.
""",
    model="gpt-4",  # or gpt-3.5-turbo
    tools=[fetch_website_content, search_documentation],
)

# ---------- Research Function ----------
def research_app(app_name: str, category: str, website: str) -> str:
    prompt = f"""
Research this application for the AI Product Ops assignment.

Application: {app_name}
Category: {category}
Website: {website}

Return the structured report as described.
"""
    result = Runner.run_sync(
        starting_agent=research_agent,
        input=prompt
    )
    return result.final_output

# ---------- Batch Processing ----------
def research_all_apps(csv_path="data/apps.csv", output_path="output/research_results.csv"):
    df = pd.read_csv(csv_path)
    results = []
    for idx, row in df.iterrows():
        print(f"Processing {row['app']} ({idx+1}/{len(df)})...")
        try:
            report = research_app(row['app'], row['category'], row['website'])
            # Extract fields manually or just save the whole report
            results.append({
                'id': row['id'],
                'app': row['app'],
                'category': row['category'],
                'report': report
            })
        except Exception as e:
            print(f"Error on {row['app']}: {e}")
            results.append({
                'id': row['id'],
                'app': row['app'],
                'category': row['category'],
                'report': f"ERROR: {str(e)}"
            })
        # Save incrementally to avoid losing progress
        pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"Done! Results saved to {output_path}")
    return results

if __name__ == "__main__":
    research_all_apps()