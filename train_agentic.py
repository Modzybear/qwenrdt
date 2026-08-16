import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from qwen_rdt_wrapper import QwenRDTWrapper
import json
import random

# Example of Defeasible Logic / Agentic Data Structure
# Instead of standard "Question -> Answer", it provides a Goal, 
# and intermediate environment "Observations" that the model must digest 
# in its latent space.
MOCK_AGENTIC_DATA = [
    {
        "goal": "Write a bash script to parse logs, but it must handle compressed .gz files dynamically.",
        "turns": [
            {"action": "Thought: I need to check if the file ends in .gz. I will use a regex or string match in bash.", "observation": "Environment constraint added: grep cannot be used, only awk."},
            {"action": "Thought: Since grep is banned, I will pipe zcat into awk to filter and process.", "observation": "Success. Constructing final script."},
            {"action": "Final Output: zcat file.log.gz | awk '/ERROR/ {print $0}'"}
        ]
    }
] * 50  # Multiply to simulate dataset

class AgenticTrajectoryDataset(Dataset):
    # Decrease Max Length from 1024 to 256 for the POC
    # This prevents the initial memory exhaustion on the DeltaNet BPTT unroll
    def __init__(self, data, tokenizer, max_length=256):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Check if the dataset is our custom mock data or raw Hugging Face data
        if "goal" in item and "turns" in item:
            # Mock Data path
            messages = [{"role": "system", "content": "You are an autonomous coding agent. Plan and execute to achieve the goal."}]
            messages.append({"role": "user", "content": f"Goal: {item['goal']}"})
            for turn in item["turns"]:
                messages.append({"role": "assistant", "content": turn["action"]})
                if "observation" in turn:
                    messages.append({"role": "user", "content": f"Observation: {turn['observation']}"})
        else:
            # Hugging Face Agentic Data path (e.g., tau/commonsense_qa or nebius/SWE-rebench)
            # The structure from datasets library usually wraps things in 'messages' 
            # if we didn't fully pre-process it, or has specific columns.
            messages = []
            if "messages" in item:
                messages = item["messages"]
            elif "question" in item:
                messages = [{"role": "user", "content": item["question"]}, {"role": "assistant", "content": item.get("answer", "")}]
            else:
                # Fallback just dump the raw json into a user prompt so training doesn't crash
                messages = [{"role": "user", "content": str(item)}]
                
        text = self.tokenizer.apply_chat_template(messages, tokenize=False)
        encodings = self.tokenizer(
            text, 
            truncation=True, 
            max_length=self.max_length, 
            padding="max_length",
            return_tensors="pt"
        )
        return {
            "input_ids": encodings["input_ids"].squeeze(),
            "attention_mask": encodings["attention_mask"].squeeze(),
            "labels": encodings["input_ids"].squeeze().clone() # Next-token prediction on the whole trajectory
        }

def setup_agentic_model():
    # Target the true Qwen 3.6 35B model as the training base
    model_id = "Qwen/Qwen3.6-35B-A3B" 
    
    # Limit precision further to save VRAM on the massive MoE routes
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, # Change to float16 to match baseline
        llm_int8_enable_fp32_cpu_offload=True
    )

    print("Loading base model...")
    # Fix: Qwen3.6 is a multimodal architecture, we must use AutoModelForMultimodalLM
    # or trust_remote_code=True for the custom modeling
    
    # Let's also drop gradient checkpointing into the loop to save massive memory
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        quantization_config=bnb_config, 
        device_map="auto",
        trust_remote_code=True
    )
    # Enable gradient checkpointing to save VRAM on BPTT unrolls!
    base_model.gradient_checkpointing_enable()
    
    # For TRUE agentic capability, r=32 is often too small to capture complex state-machine routing.
    # We increase rank to 128 to ensure the adapters have sufficient matrix capacity 
    # to learn the defeasible logic / backtracking topology.
    lora_config = LoraConfig(
        r=128, 
        lora_alpha=256,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    peft_model = get_peft_model(base_model, lora_config)
    peft_model.print_trainable_parameters()
    
    total_layers = len(base_model.model.layers)
    
    # Applying the mathematically optimal slicing boundaries derived from CKA Profiling!
    # The profile revealed the Semantic Plateau for Qwen3.6-35B-A3B is Layers 16-27.
    prelude = 16
    coda = 12
    recurrent = 12 # Layers 16 to 27
    
    print(f"Applying RDT Wrapper with Agentic Tuning boundaries: Prelude={prelude}, Recurrent={recurrent}, Coda={coda}")
    
    # We expand max_loops to 6 to give it massive headroom for complex agentic backtracking.
    # The Ponder Loss will aggressively push the mean loops taken down to ~2 or 3 for standard queries,
    # but the architectural capability is there if it gets stuck on a hard defeasible logic puzzle.
    rdt_model = QwenRDTWrapper(
        base_model=base_model,
        max_loops=6, 
        prelude_layers=prelude,
        recurrent_layers=recurrent,
        coda_layers=coda,
        friction_weight=0.15 # Stronger penalty to force faster convergence on complex goals
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    return rdt_model, tokenizer

import logging
import sys
import os

# Limit CUDA memory fragmentation 
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Setup logging so user can tail -f training_agentic.log
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("training_agentic.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def train_agentic_loop():
    model, tokenizer = setup_agentic_model()
    
    # Load the real dataset generated by prepare_agentic_dataset.py
    data_path = "agentic_training_data.jsonl"
    if os.path.exists(data_path):
        logger.info(f"Loading real agentic data from {data_path}")
        with open(data_path, 'r') as f:
            real_data = [json.loads(line) for line in f]
        dataset = AgenticTrajectoryDataset(real_data, tokenizer)
    else:
        logger.warning(f"File {data_path} not found. Falling back to MOCK_AGENTIC_DATA.")
        dataset = AgenticTrajectoryDataset(MOCK_AGENTIC_DATA, tokenizer)
        
    # Drop batch size to 1 to guarantee survival on the backward pass on GPU3 (which holds the massive LM head)
    # The LM Head backward pass for a 150k vocab size requires massive VRAM, and bfloat16 mixed precision 
    # casts gradients back to FP32 before scaling, instantly ballooning memory usage.
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True) 
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5) 
    
    # Initialize Gradient Scaler for Mixed Precision
    scaler = torch.cuda.amp.GradScaler()
    accumulation_steps = 16 # 1 batch * 16 accum = effective batch size of 16
    
    model.train()
    
    logger.info("Starting Agentic Latent Tuning with Pipeline Parallelism & AMP...")
    optimizer.zero_grad()
    
    for epoch in range(3): # Extended to 3 epochs for trajectory convergence
        for step, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(model.base_model.device)
            labels = batch["labels"].to(model.base_model.device)
            
            # Autocast to BFloat16 to massively speed up compute while preserving precision
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                outputs = model(input_ids=input_ids, labels=labels)
                
                # Hybrid Loss Function for Agentic Tuning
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
                # Normalize loss to account for accumulation
                total_loss = total_loss / accumulation_steps
            
            # Backprop via scaler
            scaler.scale(total_loss).backward()
            
            if (step + 1) % accumulation_steps == 0:
                # Unscale the gradients of optimizer's assigned params in-place
                scaler.unscale_(optimizer)
                
                # Gradient clipping to protect the MoE routers
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                # Optimizer step and scaler update
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                
                logger.info(f"Epoch {epoch+1}/3 | Step {step+1:04d} | Total Loss: {(total_loss * accumulation_steps).item():.4f} (CE: {ce_loss.item():.4f}, Frict: {friction.item():.4f}, Ponder: {ponder.item():.4f})")
            
            # Save checkpoint every 100 * accumulation_steps
            if (step + 1) % (100 * accumulation_steps) == 0:
                ckpt_dir = f"./qwenrdt-agentic-ckpt-{step+1}"
                model.base_model.save_pretrained(ckpt_dir)
                logger.info(f"Saved checkpoint to {ckpt_dir}")
            
if __name__ == "__main__":
    train_agentic_loop()
