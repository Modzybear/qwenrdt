import time
import requests
import json
import sys

# print("Waiting for server to be ready...", flush=True)
# while True:
#     try:
#         with open("serve.log", "r") as f:
#             if "QwenRDT ready for inference." in f.read().split("Finished server process")[-1]:
#                 break
#     except Exception as e:
#         print("Waiting for log file...", e)
#     time.sleep(5)

print("Server is ready! Testing...", flush=True)
try:
    response = requests.post(
        "http://localhost:11434/v1/chat/completions",
        json={
            "model": "qwenrdt:latest",
            "stream": True,
            "messages": [{"role": "user", "content": "What is a recurrent depth transformer for LLMs?"}]
        },
        stream=True,
        timeout=360
    )
    for line in response.iter_lines():
        if line:
            print(line.decode('utf-8'), flush=True)
except Exception as e:
    print(f"Error: {e}")
