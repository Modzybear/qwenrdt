# QwenRDT Continuity & Handoff Prompt

You are taking over an advanced architectural project where we have successfully trained and deployed a custom **Recurrent-Depth Transformer (RDT)** based on Qwen 32B using PyTorch, PEFT LoRA, and DeepSpeed. 

This model uses **Adaptive Computation Time (ACT)** via a Backpropagation Through Time (BPTT) loop to perform continuous latent reasoning.

## 1. What Has Been Built & Working
*   **The Model:** `QwenRDTWrapper` in `qwen_rdt_wrapper.py`. It dynamically slices the model into Prelude, Recurrent Block, and Coda. It uses a Fourier Driver signal for pacing and Cosine Similarity for early-halting (ACT).
*   **The Training:** We successfully completed a massive DeepSpeed ZeRO-3 multi-GPU fine-tuning run on a 42k-example Hybrid dataset (Math, Logic, and Software Engineering git patches) using **Implicit Chain-of-Thought (ICoT)** constraints. 
*   **The Ponder Cost:** We implemented a differentiable Ponder Cost (`ponder_loss = loops_taken * 0.05`) to force the BPTT gradients to compress the reasoning loops into faster state representations.
*   **The Artifacts:** The training successfully generated `./qwenrdt-checkpoint-11000`. We also ran a `merge_and_export.py` script that fused these 134 Million LoRA parameters into the base FP16 model, saving a standalone 62GB model to `./qwenrdt-35b-merged`.

## 2. The Current State of `serve.py`
We built a FastAPI shim (`serve.py`) to bypass standard C++ inference engines. It explicitly mocks the OpenAI API (`/v1/chat/completions`) and streams Server-Sent Events (SSE) including an initial "Unrolling latent space..." reasoning chunk to prevent the `codecuttlectl` Go harness from timing out.

**Crucial Hard-Fought Lessons:**
1.  **VRAM vs PCIe:** We initially tried to run the 32B model in 4-bit precision on a single GPU (`device_map={"": 0}`) to avoid slow PCIe transfers during loop unrolling. However, the BPTT activations blew past the 24GB limit, causing an instant `CUDA Out of Memory`. You *must* use `device_map="auto"` to split the model across GPUs, accepting the slower inference speed.
2.  **KV-Cache Explosion:** Inside `QwenRDTWrapper`, `use_cache` *must* be forcefully evaluated to `False` until the final loop to prevent $O(N)$ VRAM explosion per generated token.
3.  **Hugging Face Recursion Bug:** When using `trust_remote_code=True` on a local merged folder, `AutoModelForCausalLM` recursively calls its own `AutoConfig` resulting in an infinite stack trace. We bypassed this by explicitly mapping the base classes instead of using `auto_map`.

## 3. The Current Obstacle (Why we are handing off)
We were in the middle of launching `serve.py` after a workspace restart, but it is failing with a C++ / CUDA compilation error inside the `gptqmodel` / `awq` package:
```text
error: data member initializer is not allowed
2 errors detected in the compilation of ".../gptqmodel_ext/marlin/gptq_marlin_fp16.cu".
ModuleNotFoundError: Marlin torch.ops kernels are not properly installed.
```
This is a side effect of `AutoAWQ` and `gptqmodel` attempting to JIT-compile custom Marlin GPU kernels using the outdated `CUDA 11.5` driver natively installed on the host machine.

## Your Immediate Tasks:
1.  Read the code in `qwen_rdt_wrapper.py` and `serve.py` to understand the ACT and FastAPI integrations.
2.  Resolve the `serve.py` Marlin/CUDA compilation crash. (Hint: We are just trying to load the model for testing. You may need to bypass or uninstall the `gptqmodel` library, or explicitly instruct `serve.py` to load the standard 4-bit config via `bitsandbytes` without triggering the AWQ/Marlin compilation path).
3.  Once `serve.py` starts cleanly and prints `QwenRDT ready for inference`, confirm the Go harness (`codecuttlectl`) can hit it successfully.