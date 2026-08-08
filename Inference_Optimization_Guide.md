# QwenRDT Inference Optimization Guide

When interacting with the QwenRDT 35B model, you may notice extreme variance in response times (e.g., 2 seconds for "Capital of France?" vs. 45+ seconds for complex logic/code questions). 

This is not a bug—this is the **Adaptive Computation Time (ACT)** mechanism physically altering the depth of the neural network graph at runtime. However, it can be mathematically optimized to significantly speed up inference without sacrificing reasoning quality.

---

## 1. The Root Cause: Latent State Stabilization

In a standard transformer (like Llama 3 or standard Qwen 2), the inference time per token is perfectly deterministic. Every token passes through exactly $N$ layers once.

In **QwenRDT**, our `QwenRDTWrapper` loops the `Recurrent Block` dynamically.
*   **Simple Questions (e.g., "Capital of France?"):** The model's hidden state representations converge almost instantly. By the second loop, the Cosine Similarity hits `>0.99`. The ACT mechanism triggers an "early exit," bypasses further loops, hands off to the Coda, and outputs the answer immediately.
*   **Complex Questions (e.g., "Write a Terraform module"):** The state is highly chaotic. The model mathematically "struggles" to find a stable representation, causing the cosine similarity to hover around `0.85`. As a result, the BPTT unrolls to the absolute maximum limit (`max_loops=3` or higher, depending on the config) for **every single token generated**.

Generating 500 tokens of code with `max_loops=3` on a 32B model is effectively the computational equivalent of running a **96B parameter model** (32B * 3) for 500 tokens. This is why it takes so long.

---

## 2. Solutions to Accelerate Inference

### A. Pre-filling the Latent "Thought" Phase
Right now, the model unrolls the recurrent loops *during* the generation phase (one token at a time). 
To maintain reasoning quality but drastically improve speed, we can restrict the deep recurrent loops to the **Prefill Phase** (when the prompt is being ingested).
*   **How it works:** We allow the model to loop its states heavily (e.g., 5-10 loops) while processing the input prompt tokens. This builds a highly robust, stabilized Context Vector. Once generation begins, we restrict `max_loops=1`. 
*   **Result:** The model "thinks deeply" about the prompt once, then streams the answer at standard 32B speeds.

### B. KV-Cache State Handoff Optimization
Currently, we bypass the KV-cache during internal loops to prevent memory explosion. However, re-computing the full attention matrix for the entire context window during every single latent loop is computationally devastating.
*   **How it works:** Instead of bypassing the cache, we implement a "Cache Replacement" strategy. At the end of Loop $i$, we overwrite the $K/V$ tensors in the cache rather than appending to them.
*   **Result:** Attention calculation becomes $O(1)$ instead of $O(N^2)$ during the reasoning loops.

### C. Continuous Batching & DeepSpeed Inference
Right now, our `serve.py` script uses HuggingFace's `.generate()` method natively. This is notoriously slow for large models because it does not utilize Flash Attention 2 or continuous batching effectively.
*   **How it works:** Swap the backend from pure `transformers` to `vLLM` or `DeepSpeed-Inference`. 
*   **The Catch:** Because our architecture is custom, we cannot use off-the-shelf vLLM. We would need to write a custom vLLM "Worker" class that implements our `QwenRDTWrapper` graph and compiles it via Triton. This is an advanced engineering task but yields a 5x-10x speedup.

### D. Optimizing the Halting Epsilon ($\epsilon$)
The early-exit threshold is determined by the cosine similarity $\epsilon$. If $\epsilon = 0.999$, the model will almost never exit early. 
*   **How it works:** Lower the threshold to $\epsilon = 0.985$ inside `serve.py`. 
*   **Result:** The model will "satisfice" slightly earlier. You lose a marginal amount of mathematical perfection in the latent space, but you cut inference time in half for medium-complexity tasks.