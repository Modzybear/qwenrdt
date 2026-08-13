import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
from qwen_rdt_wrapper import QwenRDTWrapper
import time
import os

def setup_model_and_tokenizer():
    model_id = "Qwen/Qwen2.5-32B-Instruct" # Using full model for multi-GPU training
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    # Ensure pad token is set for batched training
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16
    )

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    
    print("Loading base model in 4-bit...")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map={"": local_rank},
        trust_remote_code=True
    )
    
    # Edge Case C: Long-Context Gradient Explosion (Enable Checkpointing)
    base_model.gradient_checkpointing_enable()
    
    checkpoint_dir = "./qwenrdt-checkpoint-11000"
    
    if os.path.exists(checkpoint_dir) and os.path.exists(os.path.join(checkpoint_dir, "adapter_config.json")):
        print(f"Resuming training from checkpoint: {checkpoint_dir}...")
        from peft import PeftModel
        peft_model = PeftModel.from_pretrained(base_model, checkpoint_dir, is_trainable=True)
        peft_model.print_trainable_parameters()
    else:
        print("Applying NEW PEFT LoRA adapters...")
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
    
    def find_qwen2_model(m):
        if hasattr(m, "layers"): return m
        if hasattr(m, "model"): return find_qwen2_model(m.model)
        if hasattr(m, "base_model"): return find_qwen2_model(m.base_model)
        raise Exception("Could not find Qwen2Model")
        
    core_model = find_qwen2_model(base_model)
    total_layers = len(core_model.layers)
    
    prelude = max(1, int(total_layers * (8/40)))
    coda = max(1, int(total_layers * (8/40)))
    recurrent = total_layers - prelude - coda
    
    print(f"Wrapping model in QwenRDTWrapper. Slicing: Prelude={prelude}, Recurrent={recurrent}, Coda={coda} (Total: {total_layers})")
    
    rdt_model = QwenRDTWrapper(
        base_model=base_model,
        max_loops=3,
        prelude_layers=prelude,
        recurrent_layers=recurrent,
        coda_layers=coda,
        friction_weight=0.1
    )
    
    return rdt_model, tokenizer

def prepare_dataloader(tokenizer, batch_size=1):
    print("Loading Hybrid 'Grokking' dataset from disk...")
    dataset = load_dataset("json", data_files={"train": "data/hybrid_grokking_train.jsonl"})
    
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"], 
            truncation=True, 
            max_length=256,  # Reduced back down to survive 32B BPTT graph limits
            padding="max_length"
        )
        
    print("Tokenizing dataset...")
    tokenized_dataset = dataset.map(tokenize_fn, batched=True, remove_columns=dataset["train"].column_names)
    tokenized_dataset.set_format("torch")
    
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    dataloader = DataLoader(
        tokenized_dataset["train"], 
        shuffle=True, 
        batch_size=batch_size, 
        collate_fn=data_collator
    )
    return dataloader

def train_loop(model, dataloader, epochs=1):
    print(f"Starting PoC training loop on real data for {epochs} epoch(s)...", flush=True)
    optimizer = optim.AdamW(model.parameters(), lr=2e-5)
    model.train()
    
    device = next(model.parameters()).device
    
    step = 0
    for epoch in range(epochs):
        for batch in dataloader:
            t0 = time.time()
            
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass through the RDT wrapper
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]
            
            if isinstance(outputs["friction_loss"], torch.Tensor):
                friction = outputs["friction_loss"].item()
            else:
                friction = outputs["friction_loss"]
                
            ponder = outputs.get("ponder_loss", 0.0)
            if isinstance(ponder, torch.Tensor):
                ponder = ponder.item()
                
            # Backward pass
            loss.backward()
            # Edge Case C: Long-Context Gradient Explosion (Gradient Clipping)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            t1 = time.time()
            step += 1
            
            # Extract stabilization telemetry
            sim_str = ", ".join([f"{s:.3f}" for s in outputs.get("loop_similarities", [])])
            print(f"Epoch {epoch+1} | Step {step:04d} | Loss: {loss.item():.3f} | Frict: {friction:.3f} | Ponder: {ponder:.3f} | Sims: [{sim_str}] | Time: {t1-t0:.2f}s", flush=True)
            
            # Maintain only the most recent checkpoint to save disk space
            if step % 500 == 0:
                local_rank = int(os.environ.get("LOCAL_RANK", "0"))
                if local_rank == 0:
                    print(f"Saving checkpoint at step {step}...")
                    
                    # Delete the previous checkpoint to prevent filling the disk
                    prev_step = step - 500
                    prev_path = f"./qwenrdt-checkpoint-{prev_step}"
                    if os.path.exists(prev_path):
                        import shutil
                        print(f"Removing old checkpoint {prev_path}...")
                        shutil.rmtree(prev_path)
                        
                    # Save PEFT adapter weights properly
                    if hasattr(model, "base_model") and hasattr(model.base_model, "save_pretrained"):
                        model.base_model.save_pretrained(f"./qwenrdt-checkpoint-{step}")
                    elif hasattr(model, "save_pretrained"):
                        model.save_pretrained(f"./qwenrdt-checkpoint-{step}")
                
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank == 0:
        print("Training run completed successfully. Saving final model...")
        # Save PEFT adapter weights properly
        if hasattr(model, "base_model") and hasattr(model.base_model, "save_pretrained"):
            model.base_model.save_pretrained("./qwenrdt-final-model")
        elif hasattr(model, "save_pretrained"):
            model.save_pretrained("./qwenrdt-final-model")

if __name__ == "__main__":
    rdt_model, tokenizer = setup_model_and_tokenizer()
    # Make batch sizes super small for 32B model
    dataloader = prepare_dataloader(tokenizer, batch_size=1)
    print("Model and Data setup complete. Commencing training.")
    train_loop(rdt_model, dataloader, epochs=1)
    print("Training run completed successfully.")
