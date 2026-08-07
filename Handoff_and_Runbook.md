# QwenRDT 3.6 - Handoff & Runbook

## Context & Mission Brief

You are an expert Machine Learning Architect and PyTorch Engineer. We are building the **QwenRDT 3.6 Proof of Concept (PoC)**. Our goal is to retrofit the pre-trained open-weight `Qwen/Qwen3.6-35B-A3B` Mixture-of-Experts (MoE) model with a **Recurrent-Depth Transformer (RDT)** loop to enable **Continuous Latent Reasoning** (Implicit Chain-of-Thought). This allows the model to perform iterative logic entirely in its latent space without outputting intermediate text tokens.

We are operating on a newly provisioned AWS `g5.12xlarge` (4x NVIDIA A10G GPUs, 96GB total VRAM, 48 vCPUs, 192GB RAM). 

## Hard-Fought Architectural Lessons & Current Strategy

Through extensive research into Reservoir Computing, Universal Transformers, and Implicit Reasoning (Coconut, SIM-CoT, CODI), we have locked in the following strict architectural directives:

1. **Layer Slicing (8 / 24 / 8):** Out of Qwen's 40 layers, we partition:
   - **Prelude (Layers 0-7):** Frozen. Encodes the initial prompt context.
   - **Recurrent Block (Layers 8-31):** The "Reservoir". Loops `max_loops` times.
   - **Coda (Layers 32-39):** The "Readout". Heavily trained via LoRA.
2. **Fourier Driver Signal:** Do NOT use random noise for iteration tracking. We inject a deterministic sinusoidal Fourier basis into the hidden state at the start of each unrolled loop to act as a stable "pacemaker" and prevent early-epoch chaos.
3. **Coda-Boundary Loss:** Do NOT calculate Cross-Entropy loss at every step of the unrolled loop (this destroys implicit reasoning and bloats compute). Apply standard CE loss *only* to the final unrolled output.
4. **Latent Friction (Echo-State Stabilization):** To stabilize Backpropagation Through Time (BPTT) and prevent gradient explosions, apply a Cosine Embedding Loss penalty between consecutive hidden states ($1 - \cos(H_i, H_{i+1})$). This forces thoughts to evolve smoothly.
5. **Memory Optimization:** You MUST use 4-bit QLoRA (`bitsandbytes`), aggressive PyTorch `checkpoint()` inside the recurrent loop, and `DeepSpeed ZeRO-3` (or FSDP) to distribute the 35B model across the 4x A10G GPUs.
6. **Inference (ACT):** At inference, the loop dynamically halts using Adaptive Computation Time (ACT) when latent state cosine similarity exceeds 0.99.

## Runbook: Your First Tasks

1. **Ingest the Context:** Read the current state of the repository in `/home/coder/workspace/qwenrdt`. Pay special attention to:
   - `Comprehensive_Implementation_Plan.md`
   - `Architecture_Roadmap_and_Optimizations.md`
2. **Determine Implementation Steps:** Based on your review, define the exact next technical steps to start scaffolding the PyTorch PoC. 
3. **Execute:** Provide a brief plan of action to the user, then immediately begin writing the environment setup scripts (`requirements.txt`, DeepSpeed configs) and the core PyTorch `QwenRDTWrapper` module.