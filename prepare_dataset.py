import os
import json
from datasets import load_dataset

def extract_final_answer(example):
    """
    Parses the GSM8K format and extracts ONLY the final answer.
    The goal is to force the model to use its latent loops (RDT) 
    instead of relying on generated text (explicit CoT) as a scratchpad.
    """
    # GSM8K standard format: "step 1... step 2... #### <final_answer>"
    parts = example['answer'].split('####')
    if len(parts) == 2:
        final_answer = parts[1].strip()
    else:
        # Fallback if the format is slightly different
        final_answer = example['answer'].strip()
    
    # Format as Qwen ChatML (or standard prompt-completion)
    # Using ChatML ensures it matches Qwen's base instruct tuning
    prompt = f"<|im_start|>user\n{example['question']}<|im_end|>\n<|im_start|>assistant\nThe answer is {final_answer}<|im_end|>"
    
    return {
        "question": example['question'],
        "original_answer": example['answer'],
        "implicit_answer": final_answer,
        "text": prompt
    }

def main():
    print("Downloading GSM8K dataset...")
    # Using the main split of GSM8K
    dataset = load_dataset("openai/gsm8k", "main")
    
    print("Processing dataset for Implicit Chain-of-Thought...")
    processed_train = dataset['train'].map(extract_final_answer)
    processed_test = dataset['test'].map(extract_final_answer)
    
    os.makedirs("data", exist_ok=True)
    
    train_path = "data/gsm8k_implicit_cot_train.jsonl"
    test_path = "data/gsm8k_implicit_cot_test.jsonl"
    
    print(f"Saving to {train_path}")
    processed_train.to_json(train_path)
    
    print(f"Saving to {test_path}")
    processed_test.to_json(test_path)
    
    print("\n--- Sample Processed Data ---")
    print(f"[QUESTION]:\n{processed_train[0]['question']}")
    print(f"\n[ORIGINAL CoT ANSWER (HIDDEN FROM MODEL)]:\n{processed_train[0]['original_answer']}")
    print(f"\n[IMPLICIT TARGET (WHAT THE MODEL SEES)]:\n{processed_train[0]['implicit_answer']}")
    print(f"\n[FULL FORMATTED TEXT]:\n{processed_train[0]['text']}")

if __name__ == "__main__":
    main()
