# test_tools.py
from composio_openai_agents import OpenAIAgentsProvider

print("Creating provider...")
provider = OpenAIAgentsProvider()

print("Getting tools...")
tools = provider.get_tools()

print(f"✅ Got {len(tools)} tools!")
print(f"First tool: {tools[0] if tools else 'None'}")