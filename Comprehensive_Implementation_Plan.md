# Comprehensive QwenRDT 3.6 Implementation & Execution Plan

## 1. Executive Summary
This document provides an end-to-end implementation plan for developing the **QwenRDT 3.6 Proof of Concept (PoC)**. The core objective is to retrofit a pre-trained open-weight model (Qwen 3.6 35B-A3B MoE) with a **Recurrent-Depth Transformer (RDT)** loop. This enables continuous latent reasoning, allowing the model to "think" in internal cycles without generating visible text tokens (Implicit Chain-of-Thought). We bypass complex P-KD-Q pipelines in favor of targeted Parameter-Efficient Fine-Tuning (PEFT) using 4-bit QLoRA and Backpropagation Through Time (BPTT), stabilized by Reservoir Computing (RC) principles.

## 2. Infrastructure Recommendations (AWS `us-west-2`)
Training a 35B parameter MoE with unrolled recurrent forward passes is VRAM-intensive. Using 4-bit quantization reduces the base weight footprint to ~18GB, but activation memory from BPTT (even with gradient checkpointing) requires significant headroom.

**Recommended EC2 Instance: `g5.12xlarge` or `g6.12xlarge`**
*   **Specs (`g5.12xlarge`):** 4x NVIDIA A10G GPUs (96 GB Total VRAM), 48 vCPUs, 192 GB RAM.
*   **Specs (`g6.12xlarge`):** 4x NVIDIA L4 GPUs (96 GB Total VRAM), 48 vCPUs, 192 GB RAM.
*   **Cost Efficiency:** Both instances hover around **$5.00 - $5.70 / hour** On-Demand in `us-west-2`. Utilizing a Spot Instance can reduce this to **~$2.00 - $2.50 / hour**.
*   **Storage:** 500 GB gp3 EBS volume (high throughput) to accommodate model weights and datasets.
*   *Note on single GPUs:* While a single 80GB A100 (`p4` family) is ideal, AWS generally offers A100s in 8-GPU clusters (`p4d.24xlarge`), which is cost-prohibitive (~$32/hr) for a PoC. The `g5` or `g6` multi-GPU setup provides the required memory via DeepSpeed ZeRO-3 or FSDP at a fraction of the cost.

## 3. Phase 1: Environment Setup
1.  **OS & Drivers:** Ubuntu 22.04 LTS (Deep Learning AMI recommended).
2.  **Dependencies:** 
    *   PyTorch 2.2+ (with CUDA 12.1+ support)
    *   `transformers`, `peft`, `bitsandbytes`, `accelerate`
    *   `deepspeed` (for distributing the 35B model across 4x GPUs)
3.  **HuggingFace:** Authenticate `huggingface-cli` to download the `Qwen/Qwen3.6-35B-A3B` weights.

## 4. Phase 2: Architectural Surgery (PyTorch + RC Driver)
We will wrap the standard `AutoModelForCausalLM` within a custom PyTorch `nn.Module`.
*   **Logical Partitioning:** Divide the 40 MoE layers into:
    *   *Prelude (Layers 0-7):* Encodes the prompt. (Frozen)
    *   *Recurrent Block (Layers 8-31):* The latent loop/reservoir. (Semi-frozen dynamical system)
    *   *Coda (Layers 32-39):* Decodes to tokens. (Heavily Trained via LoRA)
*   **Fourier Driver Signal:** Rather than using random noise for the `iter_embeddings`, inject a deterministic **Fourier Basis (Sine/Cosine positional encoding)** at the start of each unrolled loop ($H_{i+1} = \text{TransformerBlock}(H_i + E_{iter})$). This acts as a stable clock/pacemaker.
*   **BPTT Support:** Unroll the recurrent block sequentially `max_loops` (e.g., 3) times, aggressively applying PyTorch `checkpoint()` to prevent OOM errors.

## 5. Phase 3: Targeted QLoRA & Coda-Boundary Loss
To preserve pre-trained knowledge while teaching the model to loop efficiently:
1.  Load the base Qwen 3.6 model in **4-bit NF4 precision**.
2.  **Reservoir Readout Training:** Apply heavy LoRA adapters to the **Coda** (Layers 32-39), allowing the Recurrent Block to act as a semi-frozen fluid dynamical system with lighter LoRA bounds.
3.  **Coda-Boundary Loss & Latent Friction:**
    *   *Stop Averaging CE Loss:* Compute the Standard Cross-Entropy ($\mathcal{L}_{CE}$) **only** on the final unrolled output to save massive compute and preserve implicit reasoning depth.
    *   *Latent Consistency Penalty (Friction):* To prevent gradient explosion in BPTT, add a Cosine Embedding Loss penalty between consecutive hidden states ($1 - \cos(H_i, H_{i+1})$). This mathematically enforces the **Echo-State Property**, preventing chaotic divergence in the latent space.

## 6. Phase 4: Dataset Preparation (Implicit CoT)
Convert standard reasoning datasets (e.g., GSM8K, OpenOrca) or custom structured execution graphs (e.g., Apache AGE paths) into an Implicit Chain-of-Thought format:
*   **Input:** User prompt (e.g., a logic puzzle or structured repository dependency graph).
*   **Original Target:** Full step-by-step reasoning + final answer.
*   **RDT Target:** ONLY the final answer.
*   **Why:** By hiding the text scratchpad, the model is mathematically forced to utilize the internal latent loops to calculate deductions prior to emitting the first output token.

## 7. Phase 5: Inference & Adaptive Computation Time (ACT)
Once PEFT converges, deploy a custom inference script implementing **Adaptive Computation Time (ACT)**:
1.  **Dynamic Halting:** Monitor the `Cosine Similarity` of the hidden state vectors between loop $i$ and loop $i-1$. 
2.  **Early Exit:** If $1 - \cos(H) < \epsilon$ (e.g., similarity > 0.99), the internal reasoning representation has stabilized. Break the loop early and pass the state to the Coda readout.
3.  **Benchmarking:** Compare test set accuracy at `max_loops=1` (expected failure on complex tasks) versus ACT dynamic looping (`max_loops=3+`).