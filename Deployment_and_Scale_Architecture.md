# QwenRDT: Deployment and Scale Architecture

This document outlines the strategic pathways for taking the custom Recurrent-Depth Transformer (QwenRDT) from a PyTorch research prototype to a distributed, production-grade inference engine.

Because QwenRDT employs non-standard computational graphs—specifically Adaptive Computation Time (ACT) via latent loops and Fourier Driver injection—standard C++ inference engines (vLLM, Ollama/llama.cpp, TensorRT-LLM) cannot run it natively without significant modifications.

---

## Phase 1: Open Source Distribution (Sharing the Model)

To share the model with the community or internal engineering teams, the custom architecture must be packaged so it executes transparently.

### Strategy A: Hugging Face `trust_remote_code=True`
This is the standard approach for novel architectures (e.g., Mamba, RWKV, Jamba).
1.  **Weight Fusion:** The trained LoRA adapters must be permanently merged into the base FP16 weights using `peft_model.merge_and_unload()`.
2.  **Code Packaging:** The `QwenRDTWrapper` logic is repackaged into standard Hugging Face classes (`QwenRDTConfig`, `QwenRDTModel`, `QwenRDTForCausalLM`).
3.  **Deployment:** The Python files and weights are pushed to the HF Hub.
4.  **Usage:** Users download and run the model natively in PyTorch:
    ```python
    model = AutoModelForCausalLM.from_pretrained("org/QwenRDT-35B", trust_remote_code=True)
    ```

### Strategy B: The "Dockerized API" (Engine-Agnostic)
For users who require a plug-and-play REST endpoint (e.g., integrating into Go/Rust backends like `codecuttlectl`).
1.  **Containerization:** Package the base weights, merged LoRA weights, `serve.py` (FastAPI), and `qwen_rdt_wrapper.py` into a monolithic Docker image.
2.  **Execution:** 
    ```bash
    docker run --gpus all -p 11434:11434 org/qwenrdt-api:latest
    ```
    This abstracts away the PyTorch dependency entirely, providing an OpenAI-compatible endpoint.

---

## Phase 2: Production Scale & Speed Optimization

To serve thousands of concurrent users, the native PyTorch `.generate()` method is insufficient due to poor memory management (lack of PagedAttention) and lack of continuous batching.

### Strategy A: JIT Compilation (TorchScript / ONNX / TensorRT)
Before rewriting inference engines, leverage graph compilers to accelerate the native Python code.
1.  **Torch.compile:** In PyTorch 2.x, wrapping the model with `model = torch.compile(model)` can trace the looping graph and fuse CUDA kernels dynamically, yielding a 1.5x–2x speedup for free.
2.  **ONNX / TensorRT:** Exporting the unrolled graph to ONNX is complex due to the dynamic `break` condition (ACT). However, by fixing `max_loops`, the graph can be exported to TensorRT for massive latency reduction on NVIDIA hardware.

### Strategy B: Weight Quantization (AWQ / GPTQ)
`bitsandbytes` (NF4) is optimized for training, not inference.
1.  **Calibration:** Run the merged FP16 model through an AutoAWQ or AutoGPTQ calibration script using a sample of the training data.
2.  **Result:** The model shrinks to ~18GB, but operates with highly optimized CUDA kernels designed for rapid memory-bandwidth throughput, significantly lowering Time-To-First-Token (TTFT).

### Strategy C: Custom vLLM Integration (The Ultimate Target)
To achieve true production scale (PagedAttention, Continuous Batching):
1.  **Fork vLLM:** Create a custom model worker in the vLLM repository.
2.  **Port the Logic:** Translate the `QwenRDTWrapper` logic (the Prelude, Recurrent Block loop, and Coda) into vLLM's internal representation, calling their optimized Triton attention kernels directly inside a custom Python loop.
3.  **Result:** 10x–20x throughput increases, allowing a single 24GB GPU to serve dozens of concurrent reasoning traces.

---

## Phase 3: The "Holy Grail" Shortcut (Knowledge Distillation)

If modifying C++ inference engines is unfeasible, the most effective industry strategy is to bypass deploying the 35B model entirely.

### The P-KD-Q Pipeline (Pruning, Knowledge Distillation, Quantization)
1.  **Generate Teacher Traces:** Deploy the slow, multi-GPU 35B RDT model strictly offline. Prompt it with 200,000 highly complex software engineering and IaC tasks. Let it utilize its latent loops to generate perfect, verified outputs.
2.  **Distill into a Student:** Take those 200,000 perfect outputs and use them to train a much smaller, *standard* dense model (e.g., `Qwen2.5-7B` or `Llama-3-8B`) using standard Causal LM training (no recurrent loops).
3.  **Deploy:** The 7B "Student" model absorbs the high-quality logic of the 35B RDT "Teacher". Because the 7B model uses standard Transformer layers, it can be instantly converted to `.gguf` and run natively in Ollama, llama.cpp, or vLLM at 150+ tokens per second on consumer hardware.