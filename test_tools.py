import subprocess
import time
import urllib.request
import json
import sys

print("Waiting 15 seconds for server to start...")
time.sleep(15)

print("Server is ready. Sending test tool request...")
req = urllib.request.Request(
    'http://localhost:11434/v1/chat/completions',
    data=json.dumps({
        "messages": [{"role": "user", "content": "Can you check the weather in Paris?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}}}}],
        "stream": True
    }).encode('utf-8'),
    headers={'Content-Type': 'application/json'}
)

try:
    with urllib.request.urlopen(req) as response:
        for line in response:
            print(line.decode('utf-8'), end='')
except Exception as e:
    print(f"Request failed: {e}")
