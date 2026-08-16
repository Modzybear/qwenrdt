# Turbocharging Latent Reasoning: Agentic Long-Turn Tuning

As we move past the Proof of Concept (PoC) phase for QwenRDT, simply training the model on static Question-Answer pairs (like standard math or code snippets) severely under-utilizes the Recurrent-Depth Transformer architecture.

Because an RDT is inherently a *dynamical system* that iteratively updates a hidden state vector (via its Recurrent Block and BPTT), it is uniquely positioned to solve **Agentic Long-Turn Goals** natively in its latent space.

## 1. The Limitation of Standard Datasets
Standard datasets (like GSM8K or simple SWE-Bench splits) teach the model to map `A -> B`. 
Even with Implicit Chain of Thought (ICoT), the model unrolls a loop purely to bridge a static logical gap. 

However, real software engineering requires **Goal Planning + Execution + Observation + Adjustment**. 
If we feed an RDT a static trace, it learns static logic. To *turbocharge* latent reasoning, we must train it on **Defeasible Logic**—scenarios where initial assumptions are proven wrong, forcing the recurrent loop to aggressively mutate its hidden state mid-thought.

## 2. Expanded Data Complexity: Agentic Trajectories
For Phase 2 training, we are shifting from `Hybrid_Dataset_Plan.md` to an **Agentic Trajectory Dataset**.

### Defeasible Logic & Backtracking
The data must contain "Observations" that invalidate prior logic. 
*Example Data Structure:*
1.  **User:** "Write a Python script using `requests` to scrape this API."
2.  **Model (Latent State 1):** *Plans to use requests.get()*
3.  **Observation (Injected via Dataset):** "Error: The environment only has `urllib` installed. `requests` is banned."
4.  **Model (Latent State 2):** *Must dynamically backtrack and rewrite the plan using `urllib`.*

During Backpropagation Through Time (BPTT), the RDT learns that its latent state must remain highly malleable. The Fourier Driver signal (the positional pacemaker) acts as the temporal anchor, while the recurrent layers learn to discard outdated plans when confronted with new "Observation" tokens.

## 3. Modifying the Loss Function for Goal Execution
To optimize the model for multi-turn goal execution, we implement **Agentic Friction Loss**.

In standard RDT training, we penalize the model if the cosine similarity between loops doesn't converge to `0.985` quickly (Friction Loss). 
However, in Agentic Tuning, we *want* the hidden state to violently shift when a negative observation is encountered.

*   **Standard Tokens:** Apply high Friction Loss (force the model to think fast and stabilize).
*   **Observation Tokens:** Temporarily mask or invert the Friction Loss. When the model reads an observation, we *reward* low cosine similarity in the latent loops, encouraging the model to dramatically pivot its internal plan.

## 4. Ideal Layer Slicing (CKA Profiling)
To support this massive increase in reasoning complexity, we must discard our empirical `8 / 24 / 8` layer slice.

We run **Centered Kernel Alignment (CKA) Profiling** against the original, untrained base model (`Qwen/Qwen2.5-32B-Instruct`). By measuring the layer-wise cosine similarity of the hidden states on complex agentic prompts, we can locate the exact "Semantic Plateau". 

If the plateau starts at Layer 10 and ends at Layer 30, we restructure the wrapper:
*   **Prelude (0-9):** Thicker, allowing the model to build deeper contextual embeddings of the environment constraints before looping.
*   **Recurrent Block (10-29):** The core reasoning engine.
*   **Coda (30-39):** The readout block.

By mathematically aligning the Recurrent Block with the model's natural reasoning plateau, and feeding it Defeasible Agentic Trajectories, QwenRDT transitions from a fast code-generator to an autonomous reasoning engine.