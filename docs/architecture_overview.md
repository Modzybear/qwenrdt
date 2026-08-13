Here is a comprehensive breakdown of the QwenRDT (Recurrent-Depth Transformer) architecture, covering our structural modifications, training workflow, specialized serving infrastructure, and attention-handling mechanics.

### The QwenRDT Architecture Workflow

  flowchart TD
      subgraph Serving [Serving Infrastructure]
          Client[codecuttlectl Client] --> |HTTP POST| API[FastAPI /v1/chat/completions]
          API --> |"SSE chunk: 'Unrolling latent space...'"| Client
      end

      subgraph Architecture [QwenRDTWrapper - Model Layer]
          Input[Input Embeddings\n32B Base Model] --> Prelude[Prelude Layers\nFrozen Parameters]
          
          Prelude --> LoopStart{Recurrent Loop Phase\nMax Loops: 3}
          
          LoopStart --> FDriver[Inject Fourier Driver Signal\n(Positional Pacemaker)]
          FDriver --> Recurrent[Core Recurrent Layers\nStandard FP16 / LoRA]
          Recurrent --> Eval[Evaluate Cosine Similarity\nbetween loop states]
          
          Eval --> |Similarity <= 0.985\n& Loops < Max| LoopStart
          Eval --> |Similarity > 0.985\nOR Max Loops Reached| Halt[Dynamic Halting\nACT Triggered]
          
          Halt --> Coda[Coda Layers]
          Coda --> LMHead[LM Head / Output Logits]
      end
      
      subgraph Losses [Training Loss Components]
          LMHead --> CELoss[Cross-Entropy Loss]
          Halt --> PonderLoss[Ponder Loss\nloops_taken * 0.05]
          Eval --> Friction[Friction Loss\nEscalating non-convergence penalty]
          
          CELoss --> TotalLoss((Total Loss))
          PonderLoss --> TotalLoss
          Friction --> TotalLoss
      end

      API --> |Execute generate()| Input
      LMHead --> |Stream Response Tokens| API

--------

## 1. Core Model Architecture:  QwenRDTWrapper 

The model is built around a standard Qwen 32B FP16 base ( Qwen2ForCausalLM ), wrapped dynamically via our custom  QwenRDTWrapper . Instead of standard sequential layer execution, the wrapper functionally slices the model into three distinct phases:

• The Prelude (Frozen): The first $X$ layers read the initial token sequences. During training, these layers have  requires_grad = False  to anchor the embedding space and save VRAM.
• The Recurrent Block (The Core): The middle $Y$ layers. During inference/training, hidden states are fed back into the start of this block repeatedly (up to  max_loops ).
• The Coda: The final $Z$ layers, which take the stabilized latent representation from the Recurrent Block and map it down into the output vocab logits.

### The ACT (Adaptive Computation Time) Mechanism

To ensure the model doesn't just waste FLOPS looping pointlessly, we implemented an ACT mechanism:

1. Fourier Driver: At the start of each loop, a deterministic sinusoidal Fourier basis (a "driver signal") is injected into the hidden states. This acts as a positional "pacemaker", telling the weights exactly which iteration of the loop they are currently processing.
2. Cosine Similarity Halting: We measure the  cosine_similarity  of the hidden state vectors between $Loop_{i}$ and $Loop_{i-1}$. If the similarity exceeds 0.985 (meaning the latent representation has stabilized), the loop dynamically halts early, passing the state to the Coda.

## 2. Training Methodology & Backpropagation Through Time (BPTT)

Training an RDT requires forcing the model to "learn" how to compress its reasoning into as few loops as possible, while still maintaining high accuracy for difficult problems.

• Training Setup: The model was fine-tuned using DeepSpeed ZeRO-3 on multiple GPUs utilizing a 42k-example Hybrid dataset (Math, Logic, Software Engineering git patches).
• PEFT LoRA: Rather than a full-parameter fine-tune on a 32B model, we trained 134 Million LoRA parameters. Once training successfully yielded  ./qwenrdt-checkpoint-11000 , a  merge_and_export.py  script fused these weights permanently into a standalone 62GB model ( ./qwenrdt-35b-merged ).
• Implicit Chain-of-Thought (ICoT): The model is trained to unroll complex logic in its internal continuous latent space (the loops) rather than outputting visible reasoning tokens.

Custom Loss Functions: Standard Cross-Entropy Loss ( ce_loss ) is combined with two custom penalties to guide the BPTT unrolling:

1. Friction Loss:  (1.0 - cos_sim).mean() * (loop_idx * 0.5) . This explicitly penalizes the model when hidden states refuse to stabilize in later loops. The penalty scales up aggressively the longer the loop runs.
2. Ponder Loss:  loops_taken * 0.05 . A differentiable scalar that adds a fixed penalty for the sheer computational cost of taking extra loops, encouraging the model to collapse its reasoning speed.

## 3. Inference, VRAM Management & Serving ( serve.py )

Serving a recurrent model natively breaks many of the standard assumptions of libraries like Hugging Face and vLLM.

• The KV-Cache Explosion Problem: Standard Transformers cache Key/Value states at every layer to avoid recomputing past tokens. In an RDT, looping the states $N$ times causes the KV cache to explode at $O(N)$ per generated token.
  • The Fix: Inside the wrapper,  use_cache  is dynamically overridden to  False  for all loops except the absolute final loop.
• PCIe Bottleneck vs VRAM Constraints: Unrolling the BPTT graph creates massive activation memory spikes. An early attempt to fit the model in 4-bit precision onto a single GPU ( device_map={"": 0} ) triggered immediate CUDA OOMs. The system now strictly relies on  device_map="auto"  to parallelize the tensor layers across multiple GPUs, taking the hit on PCIe transfer speeds to ensure stability.
• The Mock Ollama API: To integrate flawlessly with the Go meta-harness ( codecuttlectl ),  serve.py  uses FastAPI to explicitly mimic Ollama's  /v1/chat/completions  REST endpoints.
• The Timeout Hack (SSE Stream): Because an RDT takes significantly longer to "think" before emitting its first token (due to loop unrolling), standard HTTP clients will timeout. We patched  serve.py  to immediately yield a Server-Sent Event (SSE) chunk containing  {"reasoning": "Unrolling latent space..."} . This keeps the HTTP socket alive and signals to the TUI harness that ACT is running.

## 4. Advanced Attention & Quantization Fixes

The  qwenrdt-35b-awq  (AWQ Quantized) path failed because of CUDA 11.5 compilation errors regarding custom Marlin GPU kernels. We are currently utilizing  BitsAndBytes  (NF4) for 4-bit load quantization as a highly stable alternative.

Beyond the compilation error, Grouped Query Attention (GQA) inherently conflicts with RDT architectures using standard inference engines:

• The GQA Mismatch: The Qwen base expects 40 Query heads but only 8 Key/Value heads. Normally,  repeat_interleave  broadcasts the K/V matrices matching the 40 Q heads. However, because we must aggressively bypass the KV-cache inside the loop (to save VRAM), this broadcast dimension is stripped, causing an instant Matrix Multiplication shape error during SDPA.
• The Explicit Expansion Fix: We injected an explicit  repeat_kv  function into the  execute_layer  loop inside the Wrapper. This manually duplicates the 8 Key/Value heads into 40 prior to entering the Scaled Dot-Product Attention (SDPA) block, keeping the matrix shapes aligned.

## 5. Future Architectural Upgrades

To push this architecture out of research and into ultra-fast production serving in the future, these are the recommended structural targets:

1. Multi-head Latent Attention (MLA): (As seen in DeepSeek-V3). By compressing K/V into a single low-dimensional latent vector ($c_t$), the Cosine Similarity calculation required for early-halting becomes exponentially faster, completely eliminating the 1024-dimension overhead friction.
2. Mamba-2 / Linear Attention: RDT loops perfectly emulate the state-space models (SSMs) paradigm. By replacing the Recurrent Block with a Mamba layer (a native state machine), $O(N^2)$ attention matrices are deleted, making the BPTT graph infinitely cheaper to unroll.
3. Triton Fused Ops: Hugging Face's Python  forward()  loop adds severe latency to recurrent execution. The ultimate fix is rewriting the Prelude, Recurrent Block (3x), and Coda into a single Fused CUDA custom kernel via Triton, allowing FlashAttention-3 to manage asymmetric GQA blocks strictly on the GPU SRAM level without returning execution context to Python.
