import subprocess
import time
import urllib.request
import json
import sys

p = subprocess.Popen(['./venv/bin/python', 'serve.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

ready = False
while True:
    line = p.stdout.readline()
    if not line:
        break
    print(line, end='')
    if "QwenRDT ready for inference" in line:
        ready = True
        break

if not ready:
    print("Server failed to start")
    p.terminate()
    sys.exit(1)

print("Server is ready. Sending test request...")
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

p.terminate()
