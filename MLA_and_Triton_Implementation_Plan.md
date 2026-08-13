# MLA & Triton Implementation Blueprint

Transitioning the QwenRDT architecture to Multi-head Latent Attention (MLA) and optimizing it with custom Triton kernels are two completely different engineering tracks. One changes the "Brain" (requires retraining), and the other changes the "Engine" (no retraining required).

---

## 1. Multi-head Latent Attention (MLA)
*Requires a FRESH training run.*

### Why it requires a fresh run:
MLA (pioneered by DeepSeek-V2/V3) is a fundamental change to the base neural network architecture. Instead of standard $W_q$, $W_k$, and $W_v$ matrices, the model projects inputs into a heavily compressed joint latent vector ($c_t$), and then up-projects that vector on the fly. You cannot retroactively apply MLA to Qwen's GQA weights—the matrix dimensions literally do not exist.

### The Implementation Plan:
To shift to MLA in the short term, we do not need to build it from scratch. We simply swap the Base Model in our pipeline.
1. **Swap the Base Model:** Change `model_id = "Qwen/Qwen2.5-32B-Instruct"` to `model_id = "deepseek-ai/DeepSeek-V2-Lite-Base"` (or its instruct equivalent).
2. **Update the Wrapper:** DeepSeek's layers are structured slightly differently in Hugging Face. We update `find_qwen2_model` to `find_deepseek_model` and target the `self_attn.q_a_proj`, `self_attn.kv_a_proj__with_mqa` matrices in our `LoraConfig`.
3. **Execute:** Relaunch the `train_real_data.py` script on our 42,000-example Hybrid Dataset. 

**The Advantage:** DeepSeek's MLA drastically reduces the KV-cache memory footprint. The RDT latent loops will run exponentially faster and consume a fraction of the VRAM, making the ACT (Adaptive Computation Time) halting mechanism much more efficient.

---

## 2. Custom Triton Kernels (FlashAttention + RDT)
*Does NOT require a fresh training run.*

### The Complexity Reality:
Writing a single, fully fused Triton kernel that calculates Grouped Query Attention, Multi-Layer Perceptrons, LoRA matrix additions, *and* a dynamic `while` loop for ACT halting all on the GPU SRAM is a massive, multi-month engineering task (on par with authoring FlashAttention-3 from scratch). 

### The "Quick Win" Triton Implementation:
Instead of rewriting the entire Transformer block in Triton, we write **Targeted Fused Kernels** for the RDT bottlenecks. Right now, during every latent loop, PyTorch has to launch separate, slow GPU kernels for:
1. Generating the Fourier Driver Tensor.
2. Adding the Driver to the Hidden States.
3. Calculating Cosine Similarity.
4. Checking the Halting Epsilon (ACT).

We can fuse these into a single `@triton.jit` kernel.

#### Example Triton Scaffold (`rdt_kernels.py`):
```python
import triton
import triton.language as tl

@triton.jit
def fused_rdt_overhead_kernel(
    hidden_states_ptr, prev_states_ptr, driver_ptr,
    cos_sim_out_ptr,
    seq_len, hidden_size,
    BLOCK_SIZE: tl.constexpr
):
    # 1. Load hidden states and previous states simultaneously from HBM to SRAM
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < (seq_len * hidden_size)
    
    h = tl.load(hidden_states_ptr + offsets, mask=mask)
    prev_h = tl.load(prev_states_ptr + offsets, mask=mask)
    driver = tl.load(driver_ptr + offsets, mask=mask)
    
    # 2. Fuse the Driver Addition directly in SRAM (No PyTorch overhead)
    h_new = h + driver
    tl.store(hidden_states_ptr + offsets, h_new, mask=mask)
    
    # 3. Compute dot product for Cosine Similarity natively in Triton
    dot = h_new * prev_h
    tl.store(cos_sim_out_ptr + offsets, dot, mask=mask)
    # (A secondary reduction block handles the sum/norm)
```

### The Implementation Plan:
1. We write `rdt_kernels.py` containing the fused Triton operations.
2. We import it into `qwen_rdt_wrapper.py`.
3. We replace the standard `torch.nn.functional.cosine_similarity` and standard tensor additions with our compiled Triton calls.
4. **The Result:** The Python inference overhead drops dramatically. The GPUs execute the latent reasoning loops seamlessly, speeding up your current Qwen weights immediately!