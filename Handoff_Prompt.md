# QwenRDT Continuity & Handoff Prompt: Qwen 3.8 Migration

You are taking over an advanced architectural project where we are building, training, and deploying a custom **Recurrent-Depth Transformer (RDT)**. Our custom `QwenRDTWrapper` implements "pondering" by dynamically looping through internal Transformer layers, penalized by a friction loss.

We are currently transitioning our base models from Qwen 3.6 to the newly released **Qwen 3.8** family.

## Hard-Fought Lessons & Technical Context
Before starting, you must understand the infrastructure and codebase roadblocks we've already solved:

1. **Hardware / NVLink (AWS P4d/A100s):** The AWS host requires the exact matching `nvidia-fabricmanager` (e.g., matching driver `595.71.05`) to be running. If it's missing or mismatched, PyTorch will instantly throw `CUDA Error 802: system not yet initialized` because UVM and NVLink fail to bind. 
2. **Docker Network / VPC Rate Limiting:** AWS limits DNS queries (1024/sec/ENI). Heavy `pip install` commands during Docker rebuilds frequently fail with `[Errno -2] Name or service not known`. Avoid unnecessary Docker rebuilds or configure deterministic DNS if you must build.
3. **DeepSpeed ZeRO-3 Initialization:** To prevent host RAM / GPU VRAM OOM crashes on massive models, the `AutoModel` *must* be instantiated strictly inside the `deepspeed.zero.Init()` context manager. 
4. **The "Nested Config" CUDA Assert Crash:** Newer Qwen multimodal models hide their actual `vocab_size` (e.g., 248,320) inside a nested `text_config` JSON dictionary. If you load it using an older `transformers` version or a patched `qwen2_moe` config, it defaults to the wrong vocab size (~151k). When the tokenizer feeds token IDs >151k, it causes a fatal `CUDA error: device-side assert triggered` (out-of-bounds index) in `Indexing.cu`. *Fix:* Always hoist the nested `text_config` dictionary properties to the root `config` object dynamically before instantiating the model.
5. **Gradient Checkpointing:** Massive BPTT (Backpropagation Through Time) unrolls in the RDT loops require gradient checkpointing. 

## Phase 1: New Session Objectives

Alibaba just released the open weights for Qwen 3.8, which feature massive improvements. Your immediate first tasks for this session are:

1. **Ingest the Documentation:** Scrape and ingest the documentation for the new models:
   - https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B
   - https://huggingface.co/Qwen/Qwen3.8-27B
2. **Architecture Breakdown:** Give me a rundown of these new models. How is their architecture fundamentally different from the Qwen 3.6 (e.g., `qwen3_5_moe`) models we were working on?
3. **Run Strategy:** Explain how to run them in our current 8x A100 environment.
4. **Serving & Triton Optimization:** How can we potentially optimize serving them? Specifically, how can we leverage our learning with custom Triton kernels to make serving these models (combined with our custom RDT recurrent loops) as fast as possible?
5. **Project Roadmap:** Outline the concrete next steps for our RDT goals given these new base models.

*Do not start writing training loops until we discuss the Phase 1 architectural rundown.*