# Comprehensive QwenRDT 3.6 Implementation & Execution Plan

## 1. Executive Summary
This document provides an end-to-end implementation plan for developing the **QwenRDT 3.6 Proof of Concept (PoC)**. The core objective is to retrofit a pre-trained open-weight model (Qwen 3.6 35B-A3B MoE) with a **Recurrent-Depth Transformer (RDT)** loop. This enables continuous latent reasoning, allowing the model to "think" in internal cycles without generating visible text tokens (Implicit Chain-of-Thought). We bypass complex P-KD-Q pipelines in favor of targeted Parameter-Efficient Fine-Tuning (PEFT) using 4-bit QLoRA and Backpropagation Through Time (BPTT).

## 2. Infrastructure Recommendations (AWS `us-west-2`)
Training a 35B parameter MoE with unrolled recurrent forward passes is VRAM-intensive. Using 4-bit quantization reduces the base weight footprint to ~18GB, but activation memory from BPTT (even with gradient checkpointing) requires significant headroom.

**Recommended EC2 Instance: `g5.12xlarge` or `g6.12xlarge`**
*   **Specs (`g5.12xlarge`):** 4x NVIDIA A10G GPUs (96 GB Total VRAM), 48 vCPUs, 192 GB RAM.
*   **Specs (`g6.12xlarge`):** 4x NVIDIA L4 GPUs (96 GB Total VRAM), 48 vCPUs, 192 GB RAM.
*   **Cost Efficiency:** Both instances hover around **$5.00 - $5.70 / hour** On-Demand in `us-west-2`. Utilizing a Spot Instance can reduce this to **~$2.00 - $2.50 / hour**.
*   **Storage:** 500 GB gp3 EBS volume (high throughput) to accommodate model weights and datasets.
*   *Note on single GPUs:* While a single 80GB A100 (`p4` family) is ideal for single-device training without model parallelism overhead, AWS generally only offers A100s in 8-GPU clusters (`p4d.24xlarge`), which is cost-prohibitive (~$32/hr) for a PoC. The `g5` or `g6` multi-GPU setup provides the required memory via DeepSpeed ZeRO-3 or FSDP at a fraction of the cost.

## 3. Phase 1: Environment Setup
1.  **OS & Drivers:** Ubuntu 22.04 LTS (Deep Learning AMI recommended).
2.  **Dependencies:** 
    *   PyTorch 2.2+ (with CUDA 12.1+ support)
    *   `transformers`, `peft`, `bitsandbytes`, `accelerate`
    *   `deepspeed` (for distributing the 35B model across 4x A10G GPUs)
3.  **HuggingFace:** Authenticate `huggingface-cli` to download the `Qwen/Qwen3.6-35B-A3B` weights.

## 4. Phase 2: Architectural Surgery (PyTorch)
We will wrap the standard `AutoModelForCausalLM` within a custom PyTorch `nn.Module`.
*   **Logical Partitioning:** Divide the 40 MoE layers into:
    *   *Prelude (Layers 0-7):* Encodes the prompt. (Frozen)
    *   *Recurrent Block (Layers 8-31):* The latent loop. (Trainable via LoRA)
    *   *Coda (Layers 32-39):* Decodes to tokens. (Frozen)
*   **Iteration Embedding:** Inject a trainable `iter_embeddings` parameter added to the hidden state at the start of each unrolled loop ($H_{i+1} = \text{TransformerBlock}(H_i + E_{iter})$).
*   **BPTT Support:** Unroll the recurrent block sequentially `max_loops` (e.g., 3) times. Apply PyTorch `checkpoint()` aggressively across the recurrent layers to prevent OOM errors.

## 5. Phase 3: Targeted QLoRA Application
To preserve pre-trained knowledge while teaching the model to loop:
1.  Load the base Qwen 3.6 model in **4-bit NF4 precision**.
2.  Apply LoRA adapters *strictly* to layers 8 through 31.
3.  Target modules: Self-attention projections (`q_proj`, `v_proj`) and MoE router mechanisms (`gate`, `up_proj`, `down_proj`).
4.  **Training Parameters:**
    *   `max_grad_norm = 1.0` (Crucial for preventing exploding gradients in BPTT).
    *   Use a linearly weighted **Trajectory Loss**, averaging the Cross-Entropy Loss of the Coda's output after *each* loop (e.g., Loop 1 = 33% weight, Loop 2 = 66% weight, Loop 3 = 100% weight).

## 6. Phase 4: Dataset Preparation (Implicit CoT)
Convert standard reasoning datasets (e.g., GSM8K, OpenOrca, or custom Terraform logic snippets) into an Implicit Chain-of-Thought format:
*   **Input:** User prompt (e.g., a logic puzzle or complex infrastructure dependency).
*   **Original Target:** Full step-by-step reasoning + final answer.
*   **RDT Target:** ONLY the final answer.
*   **Why:** By hiding the text scratchpad, the model is mathematically forced to utilize the unrolled latent loops to calculate the deductions prior to emitting the first output token.

## 7. Phase 5: Inference & Dynamic Halting
Once PEFT converges, develop a custom inference script:
1.  Monitor the `Cosine Similarity` of the hidden state vectors between loop $i$ and loop $i-1$.
2.  **Early Exit Criterion:** If similarity > 0.99, the internal representation has stabilized. Break the loop early and pass the state to the Coda.
3.  **Benchmarking:** Compare test set accuracy at `max_loops=1` (expected failure on complex tasks) versus `max_loops=3+` (expected success).