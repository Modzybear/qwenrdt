# Hybrid Dataset Architecture Plan: The "Grokking" Corpus

To transition the QwenRDT 35B model from rote memorization to true algorithmic generalization (grokking) in its latent reasoning loops, we must synthesize a massive, multi-domain "Hybrid Dataset." 

The core requirement of this dataset is that **all examples must be formatted for Implicit Chain-of-Thought (ICoT)**. The model will only see the complex prompt and the final output. The intermediate reasoning steps are explicitly removed to force the Recurrent Block to bridge the logical gap in latent space.

Target Total Size: **~150,000 to 200,000 highly curated examples.**

---

## Part 1: The Foundational Logic & Math Corpus (40%)
To teach the Recurrent Block how to maintain state, hold variables, and perform sequential transformations, we must ground it in absolute deterministic logic before introducing the chaos of software engineering.

*   **OpenOrca (Sub-sampled)**
    *   *Purpose:* General instruction following, logic extraction, and reading comprehension.
    *   *Volume:* ~30,000 high-quality reasoning examples.
    *   *Formatting:* Strip the "scratchpad" or internal monologue from the Orca targets.
*   **GSM8K & MATH**
    *   *Purpose:* Algorithmic step-tracking and numerical state preservation.
    *   *Volume:* ~20,000 examples (combining our current set with harder competition math).
*   **PrOntoQA (Provable Ontology QA)**
    *   *Purpose:* Deductive logic. "If A is B, and B is C, is A C?" This perfectly trains the BPTT loop to shift state per logical hop.
    *   *Volume:* ~10,000 examples.

## Part 2: The Software Engineering Core (40%)
The model must map its latent reasoning capabilities to code generation. Code is inherently structural; an ICoT model must "mentally" construct the AST (Abstract Syntax Tree) before outputting the string.

*   **Evol-Instruct-Code (Sub-sampled)**
    *   *Purpose:* Complex algorithmic code generation.
    *   *Volume:* ~30,000 examples (focusing on the "complex" evolved instructions).
*   **MBPP (Mostly Basic Python Problems) & HumanEval**
    *   *Purpose:* Function-level generation mapping to exact docstring requirements.
    *   *Volume:* ~5,000 examples.
*   **SWE-bench (Resolved Trajectories)**
    *   *Purpose:* Real-world repository issue resolution.
    *   *Volume:* ~15,000 examples. 
    *   *ICoT Formatting:* The prompt is the GitHub Issue text + context files. The target is the **diff/patch**. All the intermediate steps (searching, debugging) are removed, forcing the latent loop to deduce the patch.

## Part 3: The Infrastructure & Terraform Specialty (20%)
To fulfill the core objective outlined in `Automated_LLM_Fine_Tuning_Pipeline.md`, the model needs to specialize in deterministic, graph-based cloud infrastructure generation.

*   **Public Terraform Modules (Scraped/Curated)**
    *   *Purpose:* Learning the syntax and structural dependencies of HCL (HashiCorp Configuration Language).
    *   *Volume:* ~20,000 curated modules.
    *   *ICoT Formatting:* Prompt: "Design an AWS VPC with 3 private subnets, a NAT gateway, and restrictive security groups." Target: The raw `.tf` code.
*   **Kubernetes Manifests & Helm Charts**
    *   *Purpose:* Cross-training on declarative YAML state structures.
    *   *Volume:* ~10,000 examples.

---

## Implementation Pipeline

1.  **Data Ingestion Hub:** Write a pipeline (e.g., `build_hybrid_dataset.py`) that parallel-downloads these datasets from the Hugging Face Hub.
2.  **The "Scrubbing" Filter:** Apply regex and AST-parsing tools to dynamically strip `\n\nExplanation: ...` or `<thought>...</thought>` blocks from the targets.
3.  **Shuffle & Tokenize:** The dataset must be thoroughly shuffled. If the model sees 10,000 math problems in a row, it will experience catastrophic forgetting of the Python code. We interleave the domains so the Recurrent Block learns a universal latent representation for "logic."