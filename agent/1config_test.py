import os
from dotenv import load_dotenv

load_dotenv()

composio_key = os.getenv("COMPOSIO_API_KEY")
openai_key = os.getenv("OPENAI_API_KEY")

print("Composio key found:", bool(composio_key))
print("OpenAI key found:", bool(openai_key))