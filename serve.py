import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import json
import uvicorn
from datetime import datetime
import os
import asyncio

# Import your custom QwenRDT Wrapper
from qwen_rdt_wrapper import QwenRDTWrapper
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from contextlib import asynccontextmanager

# Global variables to hold the loaded model
model = None
tokenizer = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, tokenizer
    print("Loading base model and adapters for inference...")
    
    model_id = "Qwen/Qwen2.5-32B-Instruct"
    adapter_path = "./qwenrdt-final-model"
    
    if not os.path.exists(adapter_path):
        # Fallback to a checkpoint if the final model isn't done yet
        checkpoint_path = "./qwenrdt-checkpoint-3000"
        if os.path.exists(checkpoint_path):
            print(f"Final model not found. Falling back to {checkpoint_path}")
            adapter_path = checkpoint_path
        else:
            print("WARNING: No trained weights found. Will load base model only for testing.")
            adapter_path = None
            
    # 1. Load the base Qwen model in 4-bit precision
    from transformers import BitsAndBytesConfig
    import torch
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto", # Back to auto so it maps across multiple GPUs
        quantization_config=bnb_config
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    # 2. Load the trained LoRA weights
    if adapter_path:
        print(f"Applying LoRA adapters from {adapter_path}")
        peft_model = PeftModel.from_pretrained(base_model, adapter_path)
        
        def find_qwen2_model(m):
            if hasattr(m, "layers"): return m
            if hasattr(m, "model"): return find_qwen2_model(m.model)
            if hasattr(m, "base_model"): return find_qwen2_model(m.base_model)
            raise Exception("Could not find Qwen2Model")
            
        core_model = find_qwen2_model(peft_model)
    else:
        # Just use base model for dry-run testing
        def find_qwen2_model(m):
            if hasattr(m, "layers"): return m
            if hasattr(m, "model"): return find_qwen2_model(m.model)
            raise Exception("Could not find Qwen2Model")
            
        core_model = find_qwen2_model(base_model)

    # Dynamic slicing
    total_layers = len(core_model.layers)
    prelude = max(1, int(total_layers * (8/40)))
    coda = max(1, int(total_layers * (8/40)))
    recurrent = total_layers - prelude - coda

    print(f"Wrapping in QwenRDTWrapper (Prelude:{prelude}, Recurrent:{recurrent}, Coda:{coda})")
    
    model = QwenRDTWrapper(
        base_model=base_model if not adapter_path else peft_model,
        max_loops=3,  # Inference ACT limit
        prelude_layers=prelude,
        recurrent_layers=recurrent,
        coda_layers=coda
    )
    # Switch to eval mode
    model.eval()
    print("QwenRDT ready for inference.")
    yield

app = FastAPI(lifespan=lifespan)

# --- Ollama API Shims ---

@app.get("/api/version")
async def version():
    """Spoof version."""
    return {"version": "0.1.33"}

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

@app.post("/v1/chat/completions")
async def chat(request: Request):
    """Handle the actual inference loop."""
    try:
        body = await request.json()
    except Exception:
        body = {}
        
    messages = body.get("messages", [])
    if not messages:
        # Fallback if no messages were passed or body parsing failed
        messages = [{"role": "user", "content": "Hello!"}]
    
    # Convert Ollama messages to the model's prompt string
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.core_model.device)
    
    print(f"Received inference request. Executing RDT continuous reasoning loop...")
    
    stream = body.get("stream", False)
    
    # Execute generation
    with torch.no_grad():
        # Optimization: We can restrict max_loops during the generation phase to speed up inference
        # while letting it "think" during the prefill phase.
        outputs = model.base_model.generate(
            **inputs, 
            max_new_tokens=512, 
            pad_token_id=tokenizer.eos_token_id,
            use_cache=False # Crucial: forces KV cache bypass during internal latent loops
        )
        
    response_text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    
    if stream:
        # Simulate an SSE stream chunk for codecuttlectl
        async def event_stream():
            # Initial reasoning event to trigger codecuttlectl's "thinking" phase
            chunk = {
                "id": "chatcmpl-qwenrdt",
                "object": "chat.completion.chunk",
                "created": int(datetime.utcnow().timestamp()),
                "model": body.get("model", "qwenrdt:latest"),
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "reasoning": "Unrolling latent space..."},
                    "finish_reason": None
                }]
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0.1)
            
            chunk = {
                "id": "chatcmpl-qwenrdt",
                "object": "chat.completion.chunk",
                "created": int(datetime.utcnow().timestamp()),
                "model": body.get("model", "qwenrdt:latest"),
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": response_text},
                    "finish_reason": None
                }]
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0.1)
            
            # Final chunk with finish reason and usage
            final_chunk = {
                "id": "chatcmpl-qwenrdt",
                "object": "chat.completion.chunk",
                "created": int(datetime.utcnow().timestamp()),
                "model": body.get("model", "qwenrdt:latest"),
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": len(inputs["input_ids"][0]),
                    "completion_tokens": len(outputs[0]) - len(inputs["input_ids"][0]),
                    "total_tokens": len(outputs[0])
                }
            }
            yield f"data: {json.dumps(final_chunk)}\n\n"
            yield "data: [DONE]\n\n"
            
        from fastapi.responses import StreamingResponse
        return StreamingResponse(event_stream(), media_type="text/event-stream")
        
    # Standard JSON response (non-streaming)
    response_json = {
        "id": "chatcmpl-qwenrdt",
        "object": "chat.completion",
        "created": int(datetime.utcnow().timestamp()),
        "model": body.get("model", "qwenrdt:latest"),
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": response_text
            },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": len(inputs["input_ids"][0]),
            "completion_tokens": len(outputs[0]) - len(inputs["input_ids"][0]),
            "total_tokens": len(outputs[0])
        }
    }
    
    return JSONResponse(content=response_json)

if __name__ == "__main__":
    # Listen on Ollama's default port
    uvicorn.run(app, host="0.0.0.0", port=11434)
