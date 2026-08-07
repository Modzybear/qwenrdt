import torch
import json
from transformers import AutoTokenizer, GenerationConfig
from train_real_data import setup_model_and_tokenizer
import sys

def main():
    print("Loading RDT Model and Tokenizer for ACT Evaluation...")
    rdt_model, tokenizer = setup_model_and_tokenizer()
    
    # Switch to eval mode
    rdt_model.eval()
    
    print("\nLoading Test Dataset (gsm8k_implicit_cot_test.jsonl)...")
    test_data = []
    with open("data/gsm8k_implicit_cot_test.jsonl", "r") as f:
        for i, line in enumerate(f):
            if i >= 10:  # Only take 10 examples for the PoC validation
                break
            test_data.append(json.loads(line))
            
    results_1_loop = 0
    results_3_loops = 0
    
    for idx, item in enumerate(test_data):
        # We want to prompt the model up to the generation point
        prompt_parts = item["text"].split("<|im_start|>assistant\nThe answer is ")
        assert len(prompt_parts) == 2, "Formatting error in test data"
        prompt = prompt_parts[0] + "<|im_start|>assistant\nThe answer is "
        target = item["implicit_answer"]
        
        inputs = tokenizer(prompt, return_tensors="pt").to(rdt_model.base_model.device)
        
        print(f"\n--- EVALUATING EXAMPLE {idx+1}/10 ---")
        print(f"Target Answer: {target}")
        
        # Test 1: max_loops = 1 (Expected to fail on complex reasoning)
        print("\n[Condition: max_loops = 1]")
        rdt_model.max_loops = 1
        with torch.no_grad():
            outputs_1 = rdt_model.base_model.generate(
                **inputs, 
                max_new_tokens=20, 
                pad_token_id=tokenizer.eos_token_id,
                # generate hooks into the wrapper's forward pass automatically
                # we don't use cache here to prevent any state leakage in this simple script
                use_cache=False 
            )
        generated_text_1 = tokenizer.decode(outputs_1[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"Generated Output: {generated_text_1}")
        if target in generated_text_1:
            print("Status: EXACT MATCH")
            results_1_loop += 1
        else:
            print("Status: MISMATCH")
            
        # Test 2: max_loops = 3 (Expected to utilize latent reasoning)
        print("\n[Condition: max_loops = 3]")
        rdt_model.max_loops = 3
        with torch.no_grad():
            outputs_3 = rdt_model.base_model.generate(
                **inputs, 
                max_new_tokens=20, 
                pad_token_id=tokenizer.eos_token_id,
                use_cache=False
            )
        generated_text_3 = tokenizer.decode(outputs_3[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        print(f"Generated Output: {generated_text_3}")
        if target in generated_text_3:
            print("Status: EXACT MATCH")
            results_3_loops += 1
        else:
            print("Status: MISMATCH")

    print("\n" + "="*40)
    print("      ACT DIFFERENTIAL TEST RESULTS")
    print("="*40)
    print(f"Accuracy with max_loops=1 (No CoT): {results_1_loop}/10")
    print(f"Accuracy with max_loops=3 (RDT):    {results_3_loops}/10")
    print("\nNote: Because this is a 0.5B model trained for only 50 steps, absolute accuracy")
    print("will be low. The critical validation metric is the DIFFERENTIAL between the two modes.")

if __name__ == "__main__":
    main()
