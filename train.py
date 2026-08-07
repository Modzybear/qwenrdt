import torch
import torch.optim as optim
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from qwen_rdt_wrapper import QwenRDTWrapper
import time
import os

def setup_model():
    model_id = "Qwen/Qwen1.5-0.5B" # PoC baseline
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    print("Loading base model in 4-bit...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True
    )
    
    print("Applying PEFT LoRA adapters...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    peft_model = get_peft_model(base_model, lora_config)
    peft_model.print_trainable_parameters()
    
    core_model = base_model
    if hasattr(core_model, 'model') and hasattr(core_model.model, 'layers'):
        total_layers = len(core_model.model.layers)
    else:
        total_layers = 40
    
    # 8/24/8 ratio applied to whatever the layer count is
    prelude = max(1, int(total_layers * (8/40)))
    coda = max(1, int(total_layers * (8/40)))
    recurrent = total_layers - prelude - coda
    
    print(f"Wrapping model in QwenRDTWrapper. Slicing: Prelude={prelude}, Recurrent={recurrent}, Coda={coda} (Total: {total_layers})")
    
    rdt_model = QwenRDTWrapper(
        base_model=core_model,
        max_loops=3,
        prelude_layers=prelude,
        recurrent_layers=recurrent,
        coda_layers=coda,
        friction_weight=0.1
    )
    
    return rdt_model

def train_loop(model, steps=100, batch_size=2, seq_len=128):
    print(f"Starting PoC training loop for {steps} steps...", flush=True)
    optimizer = optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    
    # Determine the device the embedding layer is on to place inputs
    device = model.base_model.device
    
    for step in range(steps):
        t0 = time.time()
        
        # Generate dummy token data for PoC
        input_ids = torch.randint(0, model.config.vocab_size, (batch_size, seq_len), device=device)
        labels = input_ids.clone()
        
        optimizer.zero_grad()
        
        # Forward pass through the RDT wrapper
        outputs = model(input_ids=input_ids, labels=labels)
        loss = outputs["loss"]
        
        if isinstance(outputs["friction_loss"], torch.Tensor):
            friction = outputs["friction_loss"].item()
        else:
            friction = outputs["friction_loss"]
            
        # Backward pass
        loss.backward()
        optimizer.step()
        
        t1 = time.time()
        print(f"Step {step+1:03d}/{steps} | Total Loss: {loss.item():.4f} | Friction: {friction:.4f} | Time: {t1-t0:.2f}s", flush=True)

if __name__ == "__main__":
    rdt_model = setup_model()
    print("Model setup complete. Commencing training.")
    train_loop(rdt_model, steps=50)
    print("Training run completed successfully.")
