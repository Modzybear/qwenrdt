import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def main():
    print("Loading Base Model in FP16...")
    model_id = "Qwen/Qwen2.5-32B-Instruct"
    adapter_path = "./qwenrdt-checkpoint-11000"
    output_dir = "./qwenrdt-35b-merged"
    
    os.makedirs(output_dir, exist_ok=True)
    
    # We MUST load in 16-bit to do a clean mathematical merge!
    # BitsAndBytes 4-bit quantization does not support merge_and_unload()
    # We use device_map="cpu" to prevent OOM since we are just doing matrix additions
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True
    )
    
    print(f"Loading LoRA Adapters from {adapter_path}...")
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    
    print("Merging Adapters permanently into Base Model weights...")
    merged_model = peft_model.merge_and_unload()
    
    print(f"Saving fully fused 32B model to {output_dir}...")
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    
    print("Saving Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.save_pretrained(output_dir)
    
    print(f"\nSuccess! Model successfully merged and saved to {output_dir}")
    print("You can now run AWQ/GPTQ quantization on this folder, or compile it with TensorRT.")

if __name__ == "__main__":
    main()
