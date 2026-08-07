# QwenRDT Architecture Roadmap & Optimizations

## 1. The Layer Slicing Heuristic (PoC Baseline)
For the initial Proof of Concept (PoC) on Qwen 3.6 35B-A3B MoE, we are utilizing an **8 / 24 / 8** layer slice (out of 40 total layers). This maps to:
*   **Prelude (Layers 0-7):** "Lexical & Syntactic Encoding." Frozen during training. Processes raw syntax and prompt context into a stable initial vector.
*   **Recurrent Block (Layers 8-31):** "Deep Semantic Reasoning." Semi-frozen with lightweight LoRA adapters. Forms the dynamical system (Reservoir) that loops `max_loops` times.
*   **Coda (Layers 32-39):** "Vocabulary Projection." Heavily trained via LoRA (Reservoir Readout). Translates the final evolved latent thought back into discrete HCL/Text tokens.

**Why this ratio?** It balances VRAM constraints during Backpropagation Through Time (BPTT) against the model's capacity to perform deep logic. Too many recurrent layers = OOM errors. Too few = logic underfitting.

## 2. Production Optimization: CKA Profiling
While 8/24/8 is a robust empirical baseline, we do not need to guess for the production model. The exact optimal layer boundaries can be mathematically determined using **Centered Kernel Alignment (CKA)** or **Cosine Similarity Profiling**.

**The CKA Strategy:**
1.  Run a diverse batch of complex coding/Terraform prompts through the base, untrained Qwen 3.6 model.
2.  Calculate the similarity of the hidden states between layer $L$ and layer $L+1$.
3.  Identify the **Semantic Plateau**: The first few layers will show rapid state changes (building embeddings), followed by a long plateau of high similarity (iterative reasoning), ending with rapid changes in the final layers (softmax preparation).
4.  The mathematical boundaries of this plateau define the exact optimal start and end points for the Recurrent Block.

## 3. Future Roadmap Milestones
*   **Phase 1 (Current):** PEFT/QLoRA 4-bit PoC on `g5.12xlarge` using Implicit CoT, Coda-Boundary Loss, Latent Friction, and Fourier Driver signals.
*   **Phase 2:** CKA Profiling to optimize layer slicing.
*   **Phase 3:** Full integration of Apache AGE + pgvector graph database for historical Terraform trace injection (deterministic priming).
*   **Phase 4:** P-KD-Q Pipeline (Pruning, Knowledge Distillation, Quantization) to compress the unrolled MoE into an edge-deployable dense student model.