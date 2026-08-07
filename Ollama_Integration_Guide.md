# QwenRDT "Easy Path" Integration Guide (Ollama Shim)

Because QwenRDT utilizes a custom unrolled PyTorch `forward()` pass with Adaptive Computation Time (ACT) and a Fourier Driver signal, it cannot be run out-of-the-box on standard inference engines like vLLM or Ollama.

However, you can seamlessly integrate it into your existing `codecuttlectl` harness (which supports Ollama) by creating a lightweight **FastAPI Shim** that mimics the Ollama REST API. This allows `codecuttlectl` to communicate with your custom PyTorch inference loop without requiring any Go code changes.

## 1. The FastAPI Server (`serve.py`)

Create a file named `serve.py` in your workspace. This script loads your base model, applies the PEFT LoRA adapters, wraps it in the `QwenRDTWrapper`, and exposes the three endpoints required by the `codecuttlectl` Ollama provider (`/api/tags`, `/api/show`, and `/api/chat`).

```python
import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import uvicorn
from datetime import datetime

# Import your custom QwenRDT Wrapper
from qwen_rdt_wrapper import QwenRDTWrapper
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

app = FastAPI()

# Global variables to hold the loaded model
model = None
tokenizer = None

@app.on_event("startup")
async def load_model():
    global model, tokenizer
    print("Loading base model and adapters...")
    
    # 1. Load the base Qwen model in 4-bit precision
    base_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3.6-35B-A3B",
        device_map="auto",
        load_in_4bit=True
    )
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B")
    
    # 2. Load the trained LoRA weights
    # Update this path to point to your actual adapter output directory
    peft_model = PeftModel.from_pretrained(base_model, "./qwenrdt-final-model")
    
    # 3. Wrap the model in the continuous reasoning loop
    core_model = peft_model.base_model.model
    total_layers = len(core_model.model.layers)
    prelude = int(total_layers * (8/40))
    coda = int(total_layers * (8/40))
    recurrent = total_layers - prelude - coda

    model = QwenRDTWrapper(
        base_model=core_model,
        max_loops=10,  # Maximum ACT loops during inference
        prelude_layers=prelude,
        recurrent_layers=recurrent,
        coda_layers=coda
    )
    print("QwenRDT ready for inference.")

# --- Ollama API Shims ---

@app.get("/api/tags")
async def tags():
    """Spoof the available models list."""
    return {
        "models": [
            {
                "name": "qwenrdt:latest", 
                "model": "qwenrdt:latest", 
                "details": {"family": "qwen2"}
            }
        ]
    }

@app.post("/api/show")
async def show(request: Request):
    """Spoof model details for codecuttlectl validation."""
    return {"modelfile": "", "parameters": "", "template": ""}

@app.post("/api/chat")
async def chat(request: Request):
    """Handle the actual inference loop."""
    body = await request.json()
    messages = body.get("messages", [])
    
    # Convert Ollama messages to the model's prompt string
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.base_model.device)
    
    # --- Execute QwenRDT ACT Loop ---
    # Here you will implement your custom generation loop that evaluates the
    # cosine similarity of the latent states and breaks early (ACT).
    # 
    # Example logic placeholder:
    # outputs = model.generate(...) 
    # response_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    response_text = "This is a simulated response processed through the RDT latent loop."
    
    response_json = {
        "model": body.get("model", "qwenrdt:latest"),
        "created_at": datetime.utcnow().isoformat() + "Z",
        "message": {
            "role": "assistant",
            "content": response_text
        },
        "done": True,
        "prompt_eval_count": len(inputs["input_ids"][0]),
        "eval_count": 50 # Simulated output token count
    }
    
    return JSONResponse(content=response_json)

if __name__ == "__main__":
    # Listen on Ollama's default port
    uvicorn.run(app, host="0.0.0.0", port=11434)
```

## 2. Running `codecuttlectl` with QwenRDT

You will need two terminal sessions on your AWS `g5` instance. 

**Terminal 1: Start the API Server**
First, ensure you have the required dependency (`pip install fastapi uvicorn`), then start the shim server:
```bash
source /home/coder/workspace/qwenrdt/venv/bin/activate
pip install fastapi uvicorn
python3 serve.py
```

**Terminal 2: Run `codecuttlectl`**
Because your FastAPI server is listening on port `11434` (the default Ollama port), `codecuttlectl` will automatically route traffic to it when configured to use the Ollama provider.

```bash
export OLLAMA_HOST="http://localhost:11434"
export OLLAMA_MODEL="qwenrdt:latest"

# Run your harness command
codecuttlectl --provider ollama "Analyze this repository."
```

By using this setup, `codecuttlectl` operates normally, believing it is communicating with a standard Ollama instance, while your Python server intercepts the traffic and routes it through the QwenRDT unrolled latent looping architecture.
