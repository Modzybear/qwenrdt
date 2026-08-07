# QwenRDT: Edge Cases & Validation Runbook

This document details the critical edge cases when scaling the Recurrent-Depth Transformer (RDT) from a PoC to a 35B parameter deployment, along with the validation strategies used to mathematically prove the model is reasoning in latent space.

## 1. Critical Edge Cases & Mitigations

### A. "Identity Collapse" (Friction Weighting Issue)
*   **The Risk:** The architecture penalizes the difference between Loop $i$ and Loop $i+1$ using a Cosine Similarity Friction Loss ($1 - \cos(H_i, H_{i+1})$). If `friction_weight` is set too high (e.g., `> 0.5`), the model finds the mathematically easiest way to reduce the loss: **do nothing**. It forces the recurrent block to act as an Identity function, completely bypassing the "reasoning" step just to satisfy the penalty.
*   **The Mitigation:** We dynamically log the trajectory representations (`loop_similarities`) during training and inference. If the cosine similarity jumps to `0.999` immediately on Loop 2, the friction weight is too high. The telemetry ensures we maintain a healthy "reasoning delta."

### B. KV-Cache Duplication During Inference Loop
*   **The Risk:** During inference (`model.generate`), Transformers use `past_key_values` to cache K/V states to avoid re-computing past tokens. If we loop the Recurrent block $N$ times and unconditionally append to the KV-cache during each loop, the cache length explodes by a factor of $N$ per generated token. This causes instant Out-Of-Memory (OOM) errors on large models.
*   **The Mitigation:** The KV-cache must be conditionally bypassed during the latent loops. The recurrent iterations override `use_cache=False` until the *final* loop (the Coda-handoff loop), at which point the final KV states are legitimately saved for the next token generation step.

### C. Long-Context Gradient Explosion (BPTT Limits)
*   **The Risk:** Unrolling the Recurrent Block 3 times means the computational graph is 3x deeper. Backpropagation Through Time (BPTT) across long sequences (e.g., 4096 tokens) will easily trigger gradient explosions or VRAM exhaustion.
*   **The Mitigation:** 
    1. Aggressive **Gradient Checkpointing** (`model.gradient_checkpointing_enable()`) is enabled to trade compute for memory.
    2. Strict **Gradient Clipping** (`max_grad_norm = 1.0`) is enforced in the training loop before `optimizer.step()`.

---

## 2. Validation Steps (The ACT Evaluation)

To scientifically prove that the model is *actually reasoning in latent space* (and not just memorizing dataset distributions), we implement an Adaptive Computation Time (ACT) validation script (`evaluate_act.py`).

### Step 1: The ACT Differential Test
We evaluate the exact same test dataset under two dynamic conditions without retraining:
*   `max_loops = 1` (The model gets exactly 1 pass through the Recurrent Block. Expected to fail complex logic).
*   `max_loops = 3` (The model is allowed to "think" for 3 iterations).
*   **Success Criteria:** The exact-match accuracy of the model MUST be significantly higher at $N=3$ than $N=1$.

### Step 2: State Stabilization Telemetry
During generation, we extract the cosine similarity delta between each loop: $\Delta(H_1, H_2)$ and $\Delta(H_2, H_3)$.
*   **Success Criteria:** We expect to see the delta dynamically change based on prompt complexity. Tracking this distribution proves the model is iteratively updating its latent representation.

### Step 3: Exact-Match Evaluation on Implicit Targets
Standard generation metrics (BLEU/ROUGE) are invalid for Implicit CoT because the model only outputs the final answer.
*   **Success Criteria:** The evaluator checks if the exact string of the generated output (e.g., `"72"`) matches the `implicit_answer` field in our processed dataset.
