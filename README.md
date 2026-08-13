# QwenRDT (Recurrent-Depth Transformer)

A specialized fine-tuning and inference architecture that retrofits open-weight models (like Qwen 32B/35B MoE) with continuous latent reasoning. By unrolling a core block of transformer layers across multiple iterations (Backpropagation Through Time), the model learns to "think" in its hidden state embeddings without outputting explicit Chain-of-Thought text (Implicit CoT).

---

## 🚀 Quick Start: Chatting with the Model

Because QwenRDT uses a heavily customized PyTorch `forward()` pass with Adaptive Computation Time (ACT) and Fourier Driver signals, it **cannot** be converted to GGUF or run natively inside Ollama/vLLM. 

Instead, we use a lightweight FastAPI "Shim" that loads the PyTorch graph and pretends to be an Ollama server. This allows frontend harnesses like `codecuttlectl` to interact with it seamlessly.

### 1. Start the Inference Server
The server will automatically load the base 32B model, wrap it in the RDT architecture, and apply the latest trained LoRA checkpoint (e.g., `qwenrdt-checkpoint-3000`).

```bash
cd /home/coder/workspace/qwenrdt
source venv/bin/activate
pip install fastapi uvicorn
python serve.py
```
*(Wait until the console prints `QwenRDT ready for inference.`)*

### 2. Connect your Harness (In a new terminal)
Point your existing tools to the local shim exactly as if it were a real Ollama instance:

```bash
export OLLAMA_HOST="http://localhost:11434"
export OLLAMA_MODEL="qwenrdt:latest"

# Example using codecuttlectl:
cd /home/coder/workspace/codecuttlectl
codecuttlectl --provider ollama "A train leaves Chicago at 5pm..."
```

---

## 🧠 Training Pipeline

The training pipeline uses DeepSpeed ZeRO-3 to distribute the massive VRAM load of the unrolled 32B parameter graph across multiple GPUs.

1. **Prepare Data:** The dataset must be formatted for Implicit CoT (stripping out step-by-step logic).
    ```bash
    python prepare_dataset.py
    ```
2. **Configure Environment:** Ensure `accelerate` is configured to use the `deepspeed_config.json` profile.
3. **Launch Multi-GPU Training:**
    ```bash
    nohup accelerate launch train_real_data.py > training_35b.log 2>&1 &
    ```

---

## 📚 Project Documentation
For a deep dive into the architecture, mathematics, and validation steps, see the core documentation:
* **[Project Handoff Report](./Project_Handoff_Report.md):** Executive summary of the current state and roadmap.
* **[Hybrid Dataset Plan](./Hybrid_Dataset_Plan.md):** The blueprint for synthesizing the ~150k example "Grokking" dataset.
* **[Edge Cases & Validation](./Edge_Cases_and_Validation_Runbook.md):** How we mitigate BPTT gradient explosions, KV-cache OOMs, and identity collapse.
* **[Ollama Integration Guide](./Ollama_Integration_Guide.md):** Detailed breakdown of the FastAPI shim architecture.


## ⚡ Inference Speed & Ponder Cost

Because the model dynamically loops its transformer layers depending on question complexity (Adaptive Computation Time), a complex reasoning question may take significantly longer to generate than a simple factual question.

If the model is too slow for your production needs, you can leverage the **Ponder Cost** baked into the `train_real_data.py` script. By running a large fine-tuning job on the `Hybrid Grokking` dataset, the model is mathematically penalized for taking too many latent loops. The gradients will compress the reasoning capability into fewer loops, natively speeding up the PyTorch `.generate()` throughput over time.

For massive production scale (handling thousands of concurrent users), please see our documented strategies for converting the RDT graph into custom **vLLM** workers or utilizing offline **Knowledge Distillation**.
