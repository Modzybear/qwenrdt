import torch
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForCausalLM
import numpy as np

def profile_layer_similarities(model_id: str, prompts: list):
    # OPTIMIZATION FOR RESOURCE MANAGEMENT:
    from transformers import BitsAndBytesConfig
    # A 35B model in 4-bit only requires ~18-20GB VRAM. 
    # Since you have multiple GPUs, device_map="auto" will easily fit it without CPU offload.
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_enable_fp32_cpu_offload=True
    )
    
    print(f"Loading Multimodal base model {model_id} for profiling in 4-bit...")
    
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    # The Hugging Face repo is AutoModelForCausalLM despite taking image inputs in processor
    # Reverting the manual max_memory to just use basic auto
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        device_map="auto", 
        quantization_config=bnb_config,
        trust_remote_code=True
    )
    model.eval()

    # The model has 64 layers. A Macro-Block is 4 layers (3x DeltaNet + 1x Attention).
    num_layers = 64
    macro_block_size = 4
    num_blocks = num_layers // macro_block_size
    
    avg_similarities = np.zeros(num_blocks - 1)

    print(f"Profiling {num_blocks} Macro-Blocks across {len(prompts)} prompts...\n")

    with torch.no_grad():
        for idx, prompt in enumerate(prompts):
            print(f"Processing prompt {idx + 1}/{len(prompts)}...")
            
            # Format multimodal input (dummy image + text)
            # Create a dummy blank image to satisfy the vision encoder
            from PIL import Image
            dummy_image = Image.new('RGB', (224, 224), color = 'white')
            
            messages = [
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]}
            ]
            
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[dummy_image], return_tensors="pt").to(model.device)
            
            torch.cuda.empty_cache()
            
            # We specifically extract the hidden states
            outputs = model(**inputs, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            
            prompt_similarities = []
            
            # Compare Block boundaries: L3 vs L7, L7 vs L11, etc.
            # hidden_states[0] is embeddings. 
            # Block 0 ends at layer 3 (hidden_states[4])
            # Block 1 ends at layer 7 (hidden_states[8])
            for i in range(num_blocks - 1):
                block_end = (i + 1) * macro_block_size
                next_block_end = (i + 2) * macro_block_size
                
                state_l = hidden_states[block_end]
                state_l_plus_1 = hidden_states[next_block_end]
                
                # Move to CPU for math to prevent VRAM spikes
                state_l_cpu = state_l.detach().cpu()
                state_l_plus_1_cpu = state_l_plus_1.detach().cpu()
                
                cos_sim = F.cosine_similarity(state_l_cpu, state_l_plus_1_cpu, dim=-1)
                prompt_similarities.append(cos_sim.mean().item())
                
            avg_similarities += np.array(prompt_similarities)
            
            del outputs
            del hidden_states
            torch.cuda.empty_cache()

    avg_similarities /= len(prompts)

    print("\n=== MACRO-BLOCK SIMILARITY PROFILE ===")
    print("Block\tCosine Similarity (B vs B+1)")
    print("-" * 40)
    for i, sim in enumerate(avg_similarities):
        bar_length = int((sim - 0.90) * 100) if sim > 0.90 else 0
        bar = "█" * max(1, bar_length)
        print(f"B{i:02d}->{i+1:02d} (L{(i+1)*4-1}->L{(i+2)*4-1})\t{sim:.4f} | {bar}")

    print("\nHow to read this:")
    print("1. PRELUDE: Look for the initial rise where similarities are low/climbing.")
    print("2. RECURRENT BLOCK: The 'Semantic Plateau' where similarity stays consistently high.")
    print("3. CODA: Look for the drop-off at the end.")

if __name__ == "__main__":
    # Quick diagnostic mode to ensure it runs without timing out on smaller hardware
    # We will test 1 prompt, and only profile a subset of blocks if needed, but we'll let it run fully for 1 prompt.
    test_prompts = [
        "Solve this logic puzzle: If A is taller than B, and B is taller than C, but D is taller than A, who is the shortest?"
    ]
    
    original_base_model_id = "Qwen/Qwen3.8-27B" 
    
    print(f"Targeting original base model: {original_base_model_id} to discover natural semantic plateau.")
    profile_layer_similarities(original_base_model_id, test_prompts)
