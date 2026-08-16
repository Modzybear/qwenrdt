import re
import json

response_text = """Sure, let me check the weather.
<tool_call>
{"name": "get_weather", "arguments": {"location": "Paris"}}
</tool_call>
<tool_call>
{"name": "get_weather", "arguments": {"location": "London"}}
</tool_call>
"""

tool_calls = []
# Find all occurrences of <tool_call>...</tool_call>
pattern = r"<tool_call>\s*(.*?)\s*</tool_call>"
matches = re.finditer(pattern, response_text, re.DOTALL)

clean_text = re.sub(pattern, "", response_text, flags=re.DOTALL).strip()

for i, match in enumerate(matches):
    try:
        call_data = json.loads(match.group(1))
        tool_calls.append({
            "index": i,
            "id": f"call_qwen_{i}",
            "type": "function",
            "function": {
                "name": call_data["name"],
                "arguments": json.dumps(call_data["arguments"])
            }
        })
    except Exception as e:
        print("Failed to parse tool call:", e)

print("Clean text:", clean_text)
print("Tool calls:", json.dumps(tool_calls, indent=2))
