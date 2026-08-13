import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from qwen_rdt_wrapper import QwenRDTWrapper
import time

def main():
    model_path = "./qwenrdt-35b-merged"
    print(f"Loading merged weights from {model_path} in 4-bit precision...")
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )
    
    # We must explicitly use Qwen2 architectures, skipping trust_remote_code
    # to avoid the circular AutoConfig recursion bug inside the merged folder.
    from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
    base_model = Qwen2ForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        quantization_config=bnb_config
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Apply our custom wrapper manually just like serve.py
    core_model = base_model.model
    total_layers = len(core_model.layers)
    prelude = max(1, int(total_layers * (8/40)))
    coda = max(1, int(total_layers * (8/40)))
    recurrent = total_layers - prelude - coda

    print(f"Wrapping in QwenRDTWrapper (Prelude:{prelude}, Recurrent:{recurrent}, Coda:{coda})")
    
    model = QwenRDTWrapper(
        base_model=base_model,
        max_loops=3,
        prelude_layers=prelude,
        recurrent_layers=recurrent,
        coda_layers=coda
    )
    model.eval()
    
    print("\nModel successfully loaded! Ready for inference.")
    
    # Test Prompts
    prompts = [
        "What is the capital of France?",
    ]
    
    for prompt_text in prompts:
        print("\n" + "="*50)
        print(f"PROMPT: {prompt_text}")
        print("="*50)
        
        messages = [{"role": "user", "content": prompt_text}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.core_model.device)
        
        print("Thinking (Unrolling latent space)...")
        t0 = time.time()
        
        with torch.no_grad():
            outputs = model.base_model.generate(
                **inputs, 
                max_new_tokens=256, 
                pad_token_id=tokenizer.eos_token_id,
                use_cache=False
            )
            
        t1 = time.time()
        response_text = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        
        print(f"\nRESPONSE:\n{response_text}")
        print(f"\n[Time taken: {t1-t0:.2f} seconds]")

if __name__ == "__main__":
    main()
