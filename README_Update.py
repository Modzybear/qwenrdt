import re

with open('/home/coder/workspace/qwenrdt/README.md', 'r') as f:
    readme = f.read()

new_section = """
## ⚡ Inference Speed & Ponder Cost

Because the model dynamically loops its transformer layers depending on question complexity (Adaptive Computation Time), a complex reasoning question may take significantly longer to generate than a simple factual question.

If the model is too slow for your production needs, you can leverage the **Ponder Cost** baked into the `train_real_data.py` script. By running a large fine-tuning job on the `Hybrid Grokking` dataset, the model is mathematically penalized for taking too many latent loops. The gradients will compress the reasoning capability into fewer loops, natively speeding up the PyTorch `.generate()` throughput over time.

For massive production scale (handling thousands of concurrent users), please see our documented strategies for converting the RDT graph into custom **vLLM** workers or utilizing offline **Knowledge Distillation**.
"""

if "## ⚡ Inference Speed" not in readme:
    with open('/home/coder/workspace/qwenrdt/README.md', 'a') as f:
        f.write("\n" + new_section)
