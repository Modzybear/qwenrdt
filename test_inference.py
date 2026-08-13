import urllib.request
import json

req = urllib.request.Request(
    'http://localhost:11434/v1/chat/completions',
    data=json.dumps({
        "messages": [{"role": "user", "content": "What is 2+2?"}],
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
