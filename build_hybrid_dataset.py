import os
import json
from datasets import load_dataset
import random

def format_swe_fixer(example):
    """
    Format SWE-Fixer-Train-110K to Implicit CoT.
    Input: Issue text + Context
    Output: The Patch (No reasoning/scratchpad)
    """
    prompt = f"<|im_start|>system\nYou are an expert software engineer. Generate the git patch that fixes the issue.<|im_end|>\n<|im_start|>user\n{example.get('issue_text', '')}\n\nContext:\n{example.get('context', '')}<|im_end|>\n<|im_start|>assistant\n"
    
    return {
        "text": prompt + example.get('patch', '') + "<|im_end|>",
        "domain": "swe"
    }

def format_openorca(example):
    """
    Format OpenOrca to Implicit CoT.
    Input: System + Question
    Output: Final Answer (stripped of any obvious CoT markers if possible)
    """
    prompt = f"<|im_start|>system\n{example.get('system_prompt', '')}<|im_end|>\n<|im_start|>user\n{example.get('question', '')}<|im_end|>\n<|im_start|>assistant\n"
    
    # Very basic scrubbing (in production, we'd use regex for "Step 1", "Let's think", etc.)
    answer = example.get('response', '')
    if "####" in answer:
        answer = answer.split("####")[-1].strip()
        
    return {
        "text": prompt + answer + "<|im_end|>",
        "domain": "logic"
    }

def format_gsm8k(example):
    """Format GSM8K mathematically."""
    prompt = f"<|im_start|>user\n{example['question']}<|im_end|>\n<|im_start|>assistant\nThe answer is "
    parts = example['answer'].split('####')
    final_answer = parts[1].strip() if len(parts) == 2 else example['answer'].strip()
    
    return {
        "text": prompt + final_answer + "<|im_end|>",
        "domain": "math"
    }

def main():
    print("Preparing the Hybrid 'Grokking' Dataset Pipeline...")
    os.makedirs("data", exist_ok=True)
    
    hybrid_dataset = []
    
    # 1. Foundation: GSM8K Math (Target: ~7k)
    print("Loading GSM8K...")
    try:
        ds_math = load_dataset("openai/gsm8k", "main", split="train")
        for item in ds_math:
            hybrid_dataset.append(format_gsm8k(item))
        print(f"Added {len(ds_math)} Math examples.")
    except Exception as e:
        print(f"Error loading GSM8K: {e}")

    # 2. Logic: OpenOrca subset (Target: ~20k)
    # We use streaming to just grab the first 20k to save disk space during build
    print("Loading OpenOrca subset...")
    try:
        ds_orca = load_dataset("Open-Orca/OpenOrca", split="train", streaming=True)
        count = 0
        for item in ds_orca:
            if count >= 20000: break
            hybrid_dataset.append(format_openorca(item))
            count += 1
        print(f"Added {count} Logic examples.")
    except Exception as e:
        print(f"Error loading OpenOrca: {e}")

    # 3. SWE: Synthesized repo-level issues
    # Since SWE-Fixer-Train-110K is massive, we will simulate the ingestion logic here 
    # using a smaller high-quality code dataset as a placeholder for the pipeline build
    print("Loading Code/SWE subset (using flytech/python-codes-25k for speed)...")
    try:
        ds_code = load_dataset("flytech/python-codes-25k", split="train")
        count = 0
        for item in ds_code:
            # Reformat this specific dataset's structure
            prompt = f"<|im_start|>user\n{item['instruction']}<|im_end|>\n<|im_start|>assistant\n```python\n"
            text = prompt + item['output'] + "\n```<|im_end|>"
            hybrid_dataset.append({"text": text, "domain": "swe"})
            count += 1
            if count >= 15000: break
        print(f"Added {count} SWE/Code examples.")
    except Exception as e:
        print(f"Error loading Code dataset: {e}")

    print(f"\nTotal examples collected: {len(hybrid_dataset)}")
    print("Shuffling interleaving domains to prevent catastrophic forgetting...")
    random.shuffle(hybrid_dataset)
    
    output_path = "data/hybrid_grokking_train.jsonl"
    print(f"Writing to {output_path}...")
    
    with open(output_path, 'w') as f:
        for item in hybrid_dataset:
            f.write(json.dumps(item) + '\n')
            
    print("Dataset generation complete!")

if __name__ == "__main__":
    main()
