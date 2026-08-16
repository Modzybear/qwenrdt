import torch
import json
import logging
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from qwen_rdt_wrapper import QwenRDTWrapper
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from accelerate import Accelerator
from accelerate.utils import set_seed

# Limit CUDA memory fragmentation 
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("training_accelerate.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class AgenticTrajectoryDataset(Dataset):
    def __init__(self, hf_dataset, tokenizer, max_length=256):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        messages = []
        if "goal" in item and "turns" in item:
            messages = [{"role": "system", "content": "You are an autonomous coding agent. Plan and execute to achieve the goal."}]
            messages.append({"role": "user", "content": f"Goal: {item['goal']}"})
            for turn in item["turns"]:
                messages.append({"role": "assistant", "content": turn["action"]})
                if "observation" in turn:
                    messages.append({"role": "user", "content": f"Observation: {turn['observation']}"})
        elif "messages" in item:
            messages = item["messages"]
        elif "question" in item:
            messages = [{"role": "user", "content": item["question"]}, {"role": "assistant", "content": item.get("answer", "")}]
        else:
            messages = [{"role": "user", "content": str(item)}]
                
        text = self.tokenizer.apply_chat_template(messages, tokenize=False)
        encodings = self.tokenizer(
            text, 
            truncation=True, 
            max_length=self.max_length, 
            padding="max_length",
            return_tensors="pt"
        )
        labels = encodings["input_ids"].squeeze().clone()
        labels[encodings["attention_mask"].squeeze() == 0] = -100
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        # Add a dimension for batching since DataLoaders will stack
        return {
            "input_ids": encodings["input_ids"].squeeze(),
            "attention_mask": encodings["attention_mask"].squeeze(),
            "labels": labels
        }

def setup_agentic_model(accelerator):
    model_id = "Qwen/Qwen3.6-35B-A3B" 
    
    logger.info(f"Loading base model natively in bfloat16 on GPU {accelerator.local_process_index}...")
    from transformers import AutoModelForMultimodalLM
    import deepspeed
    
    with deepspeed.zero.Init():
        base_model = AutoModelForMultimodalLM.from_pretrained(
            model_id, 
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )

    # Enable gradient checkpointing for VRAM survival on massive BPTT unrolls
    base_model.gradient_checkpointing_enable()
    
    lora_config = LoraConfig(
        r=128, 
        lora_alpha=256,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    peft_model = get_peft_model(base_model, lora_config)
    
    prelude, recurrent, coda = 16, 12, 12
    
    rdt_model = QwenRDTWrapper(
        base_model=peft_model,
        max_loops=6, 
        prelude_layers=prelude,
        recurrent_layers=recurrent,
        coda_layers=coda,
        friction_weight=0.15 
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    return rdt_model, tokenizer

def main():
    set_seed(42)
    # We drop accumulation steps from 4 down to 1 because we have 8 GPUs and plenty of VRAM
    # to run a natively large batch size!
    accelerator = Accelerator(gradient_accumulation_steps=1)
    
    rdt_model, tokenizer = setup_agentic_model(accelerator)
    
    data_path = "agentic_training_data.jsonl"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Missing {data_path}")

    logger.info("Memory-mapping dataset via HuggingFace Datasets...")
    hf_dataset = load_dataset("json", data_files=data_path, split="train[:500]")
    dataset = AgenticTrajectoryDataset(hf_dataset, tokenizer)
    
    # We load 4 items per GPU. With 8 GPUs, that's a true simultaneous batch size of 32!
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True) 
    
    optimizer = torch.optim.AdamW(rdt_model.parameters(), lr=5e-5)
    
    # Pass everything to Accelerate!
    rdt_model, optimizer, dataloader = accelerator.prepare(
        rdt_model, optimizer, dataloader
    )

    rdt_model.train()
    
    epochs = 3
    logger.info("Starting Accelerated Agentic Latent Tuning...")
    
    for epoch in range(epochs):
        for step, batch in enumerate(dataloader):
            with accelerator.accumulate(rdt_model):
                input_ids = batch["input_ids"]
                labels = batch["labels"]
                
                # Fix for HF wrappers skipping gradient checkpointing on int inputs
                if isinstance(input_ids, torch.Tensor) and input_ids.dtype.is_floating_point:
                    input_ids.requires_grad_(True)
                    
                outputs = rdt_model(input_ids=input_ids, attention_mask=batch["attention_mask"], labels=labels)
                
                ce_loss = outputs["loss"]
                friction = outputs["friction_loss"] if not isinstance(outputs["friction_loss"], torch.Tensor) else outputs["friction_loss"].item()
                ponder = outputs["ponder_loss"] if not isinstance(outputs["ponder_loss"], torch.Tensor) else outputs["ponder_loss"].item()
                
                if friction < -0.5:
                    friction = torch.tensor(-0.5, device=ce_loss.device, requires_grad=True)
                elif isinstance(friction, float):
                    friction = torch.tensor(friction, device=ce_loss.device, requires_grad=True)
                    
                if isinstance(ponder, float):
                    ponder = torch.tensor(ponder, device=ce_loss.device, requires_grad=True)
                
                total_loss = ce_loss + friction + ponder
                
                accelerator.backward(total_loss)
                
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(rdt_model.parameters(), 1.0)
                
                optimizer.step()
                optimizer.zero_grad()
                
            if accelerator.is_main_process and (step + 1) % accelerator.gradient_accumulation_steps == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} | Step {step+1:04d} | Total Loss: {total_loss.item():.4f} (CE: {ce_loss.item():.4f}, Frict: {friction.item():.4f}, Ponder: {ponder.item():.4f})")
            
            # Save Checkpoint
            if accelerator.is_main_process and (step + 1) % (100 * accelerator.gradient_accumulation_steps) == 0:
                ckpt_dir = f"./qwenrdt-agentic-accel-ckpt-{step+1}"
                unwrapped_model = accelerator.unwrap_model(rdt_model)
                unwrapped_model.base_model.save_pretrained(ckpt_dir)
                logger.info(f"Saved checkpoint to {ckpt_dir}")

if __name__ == "__main__":
    main()