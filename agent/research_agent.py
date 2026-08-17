# agent/research_agent.py
import os
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from agents import Agent, Runner, function_tool

load_dotenv('.env', override=True)

# ---------- Custom Tools ----------
@function_tool
def fetch_website_content(url: str) -> str:
    """Fetch and extract main text content from a URL."""
    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        resp = requests.get(url, timeout=10, headers=headers)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, 'html.parser')
        for tag in soup(['script', 'style', 'nav', 'footer', 'header']):
            tag.decompose()
        text = soup.get_text(separator=' ', strip=True)
        return text[:8000]  # limit to avoid token overflow
    except Exception as e:
        return f"Error: {str(e)}"

@function_tool
def search_documentation(app_name: str, website: str) -> str:
    """Try common documentation paths."""
    common_paths = ['/docs', '/documentation', '/developers', '/api', '/developer']
    for path in common_paths:
        try:
            url = website.rstrip('/') + path
            resp = requests.get(url, timeout=5)
            if resp.status_code == 200:
                return f"Found at {url}\n" + fetch_website_content(url)
        except:
            pass
    return f"No documentation found for {app_name}"

# ---------- Agent ----------
research_agent = Agent(
    name="Product Ops Research Agent",
    instructions="""
You are a product researcher. Given an app name, category, and website, produce a structured report.

Use the tools to fetch website and documentation content. Base your answers on that content.

Output exactly these fields:
APP: [name]
CATEGORY: [category]
WHAT_IT_DOES: one sentence
AUTH_METHODS: OAuth2 / API key / Basic / Bearer / Other / Unknown
SELF_SERVE_OR_GATED: Self-serve / Trial / Paid / Admin approval / Contact sales / Unknown
API_SURFACE: REST / GraphQL / SDK / Webhooks / etc.
API_BREADTH: Narrow / Medium / Broad / Unknown
MCP: Existing / No / Unknown
BUILDABILITY: Easy / Possible / Difficult / Blocked
MAIN_BLOCKER: [blocker or None]
EVIDENCE: [URLs]
CONFIDENCE: High / Medium / Low
RESEARCH_NOTES: brief explanation

Never guess – if not found, write "Unknown".
""",
    model="gpt-4o-mini",
    tools=[fetch_website_content, search_documentation],
)

# ---------- Single research function ----------
def research_app(app_name: str, category: str, website: str) -> str:
    prompt = f"""
Research this app:
App: {app_name}
Category: {category}
Website: {website}

Return the structured report.
"""
    result = Runner.run_sync(starting_agent=research_agent, input=prompt)
    return result.final_output

# ---------- Batch processing ----------
def research_all_apps(csv_path="data/apps.csv", output_path="output/research_results.csv"):
    import pandas as pd
    df = pd.read_csv(csv_path)
    results = []
    for idx, row in df.iterrows():
        print(f"Processing {row['app']} ({idx+1}/{len(df)})...")
        try:
            report = research_app(row['app'], row['category'], row['website'])
            results.append({'id': row['id'], 'app': row['app'], 'category': row['category'], 'report': report})
        except Exception as e:
            results.append({'id': row['id'], 'app': row['app'], 'category': row['category'], 'report': f"ERROR: {e}"})
        # Save incrementally
        pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")

if __name__ == "__main__":
    research_all_apps()