# Future-Proofing QwenRDT: Expanding Knowledge and Context Windows

Because the QwenRDT architecture utilizes a frozen base model and a continuous latent reasoning loop steered by LoRA adapters, expanding its capabilities requires specific strategies. You cannot simply resume training the adapters with new data if you want to fundamentally alter the base model's capacity.

Here is the architectural roadmap for expanding the model's knowledge base and context window in the future.

---

## 1. Expanding the Model's Factual Knowledge Base

LoRA adapters (the 134M parameters we are training) are excellent at teaching a model **how to reason** (behavioral cloning, logic tracking, graph state updates). They are notoriously terrible at learning **new facts**. If you try to teach Qwen about a Terraform provider released in 2027 by training LoRA adapters on the documentation, the model will likely hallucinate or suffer from catastrophic forgetting.

### Strategy A: Retrieval-Augmented Generation (RAG)
*   **The Concept:** Do not train facts into the weights. Inject facts into the context window.
*   **How it works with RDT:** Because our model is trained to "think" deeply during the prefill phase, you can fetch the 2027 Terraform documentation via an external system (like `codecuttlectl` running a web search) and paste it into the prompt. The RDT architecture will read the docs, unroll its latent loops to internalize the new constraints, and generate perfect code. This relies on the model's *reasoning* capability rather than its *memory*.

### Strategy B: Continual Pre-Training (CPT) -> LoRA Porting
*   **The Concept:** If you absolutely must bake new facts into the weights (e.g., teaching it a proprietary, internal programming language), you must update the Base Model.
*   **How it works:**
    1. Unhook the RDT LoRA adapters.
    2. Run a standard, non-looping Continual Pre-Training (CPT) run on the base `Qwen2.5-32B` using massive clusters of unstructured text.
    3. Re-attach the RDT LoRA adapters. Because LoRA targets fundamental attention projections, the reasoning capabilities often transfer cleanly to the newly updated base model weights.

---

## 2. Increasing the Context Window

Currently, we artificially truncated the `max_length` to 256 tokens during training because the BPTT unrolled gradient graph consumes massive amounts of VRAM. However, during *inference*, you want the model to process 32k+ tokens.

### Strategy A: RoPE Scaling (Inference Time)
Qwen models use Rotary Position Embeddings (RoPE). The base `Qwen2.5-32B-Instruct` natively supports up to a 128k context window.
*   **The Good News:** Because our `QwenRDTWrapper` intercepts and correctly propagates the native `position_embeddings`, our LoRA adapters do not destroy Qwen's ability to extrapolate sequences.
*   **The Action:** During inference (`serve.py`), you can pass context windows up to 32k tokens. The model will seamlessly apply its latent reasoning loops to the long context. The only limitation is inference VRAM (which is much lower than training VRAM since no gradients are stored).

### Strategy B: Context Extension Training (YaRN / Linear Scaling)
If you find the RDT model degrades in reasoning quality when prompts exceed 8k tokens (because it only trained on 256-token patches), you must scale the context during training.
*   **The Concept:** We must train on long sequences without triggering OOM on the BPTT graph.
*   **How it works with RDT:**
    1. Apply **Ring Attention** or **Sequence Parallelism** (e.g., DeepSpeed Ulysses). This partitions the sequence length itself across the 4 GPUs (GPU 0 handles tokens 1-1024, GPU 1 handles 1025-2048, etc.).
    2. Train on long-context datasets (e.g., entire GitHub repositories at once).
    3. The BPTT graph is now distributed dimensionally across the GPUs, allowing the RDT loop to train on massive contexts without memory fragmentation.

---

## 3. Knowledge Distillation: The 2.4T to 27B Pipeline

Given the release of the massive Qwen3.8-2.4T-A95B MoE, we have access to a state-of-the-art reasoning oracle. While the 2.4T model is too large for local hardware constraints, we will leverage it to enhance the 27B model's capabilities in future refinements.

### The Strategy: Distilling Latent Reasoning Traces
Instead of training the 2.4T model, we will use it to generate highly sophisticated reasoning traces, which will be embedded into our 27B RDT loops.

1.  **Teacher Generation:** Run the Qwen3.8-2.4T model on a multi-node cluster (or API) to process our hardest agentic/coding datasets. Because Qwen 3.8 natively supports `<think>` modes, the 2.4T model will output expansive, step-by-step logic chains and intermediate computations.
2.  **Dataset Construction:** Extract the `<think>` blocks and the final trajectories from the 2.4T model. Filter for successful outcomes to create a highly curated dataset of "oracle reasoning."
3.  **Student RDT Loop Injection:** We will train our `Qwen3.8-27B` base model + our `QwenRDTWrapper` loops on these specific distillation traces. The objective is to train the adapter layers and recurrent loops inside the 27B model to autonomously replicate the internal state representations and logic depth originally produced by the 2.4T parameter model. 
4.  **Result:** The 27B model (deployable on a single 8x A100 node) learns to apply the heavy "pondering" behavior of a trillion-parameter model, using dynamic depth-wise looping (RDT) to compensate for its smaller parameter count.