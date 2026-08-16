import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"

import torch
import json
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments, Trainer
from qwen38_init_patch import patch_and_load_config
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers.trainer_utils import get_last_checkpoint
from qwen_rdt_wrapper import QwenRDTWrapper
import deepspeed
from torch.utils.data import Dataset

from datasets import load_dataset

logger = logging.getLogger(__name__)
class AgenticTrajectoryDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=512): # Reduced to minimal context for training sanity
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        
        if "goal" in item and "turns" in item:
            messages = [{"role": "system", "content": "You are an autonomous coding agent. Plan and execute to achieve the goal."}]
            messages.append({"role": "user", "content": f"Goal: {item['goal']}"})
            for turn in item["turns"]:
                messages.append({"role": "assistant", "content": turn["action"]})
                if "observation" in turn:
                    messages.append({"role": "user", "content": f"Observation: {turn['observation']}"})
        else:
            messages = []
            if "messages" in item:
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
        
        input_ids = encodings["input_ids"].squeeze()
        
        # Build think_mask to zero out friction/ponder loss during <think> blocks
        # 1.0 = normal token (apply friction), 0.0 = think token (no friction)
        think_mask = torch.ones_like(input_ids, dtype=torch.float32)
        in_think = False
        # Qwen 3.8 thinking tokens
        think_start_id = 248068
        think_end_id = 248069
        
        for i in range(len(input_ids)):
            if input_ids[i] == think_start_id:
                in_think = True
            
            if in_think:
                think_mask[i] = 0.0
                
            if input_ids[i] == think_end_id:
                in_think = False
        
        return {
            "input_ids": input_ids,
            "attention_mask": encodings["attention_mask"].squeeze(),
            "labels": input_ids.clone(),
            "think_mask": think_mask
        }

# Custom Trainer to handle RDT specific losses
class RDTTrainer(Trainer):
    def _move_model_to_device(self, model, device):
        # The base model is natively sharded using device_map="auto"
        # Calling .to(device) puts the whole model on a single GPU, which causes an OOM crash.
        pass

    def _wrap_model(self, model, training=True, dataloader=None):
        # Disable ALL internal distributed wrapping!
        # Our model handles its own multi-GPU dispatch natively via `device_map="auto"`.
        return model

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Ensure inputs to the model require gradients if they are floating point
        # This is a critical requirement for gradient checkpointing to function properly inside HF wrappers
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor) and v.dtype.is_floating_point:
                v.requires_grad_(True)
                
        outputs = model(
            input_ids=inputs.get("input_ids"),
            attention_mask=inputs.get("attention_mask"),
            labels=inputs.get("labels"),
            think_mask=inputs.get("think_mask")
        )
        
        ce_loss = outputs["loss"]
        friction = outputs["friction_loss"]
        ponder = outputs["ponder_loss"]
        
        if isinstance(friction, float):
            friction = torch.tensor(friction, device=ce_loss.device if ce_loss is not None else "cpu", requires_grad=True)
        if isinstance(ponder, float):
            ponder = torch.tensor(ponder, device=ce_loss.device if ce_loss is not None else "cpu", requires_grad=True)
            
        # Ensure we have a valid cross entropy loss
        if ce_loss is None:
            # Fallback if the underlying model didn't return loss (e.g., if labels were malformed)
            logits = outputs.get("logits")
            labels = inputs.get("labels")
            if logits is not None and labels is not None:
                # Shift so that tokens < n predict n
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
                
                # IMPORTANT: Qwen 3.8 Vocab Size is 248320, but the output logits may be smaller if not correctly patched.
                # If a token in labels is out of bounds of the vocab dimension, CUDA asserts!
                vocab_size = shift_logits.size(-1)
                
                # Mask out padding AND any tokens that exceed the vocab size bounds
                shift_labels = torch.where(
                    (shift_labels >= vocab_size) | (shift_labels < 0),
                    torch.tensor(-100, device=shift_labels.device),
                    shift_labels
                )
                
                loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
                ce_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            else:
                ce_loss = torch.tensor(0.0, device=friction.device, requires_grad=True)
                
        # Clamp inverted friction to prevent representation collapse
        if hasattr(friction, "to"):
            friction = friction.to(ce_loss.device)
        if hasattr(ponder, "to"):
            ponder = ponder.to(ce_loss.device)
            
        friction = torch.clamp(friction, min=-0.5)
        
        total_loss = ce_loss + friction + ponder
        
        # HF Trainer strongly asserts that the returned loss is on the original input device
        # which is usually cuda:0 when using device_map.
        input_device = inputs["input_ids"].device if "input_ids" in inputs else "cuda:0"
        total_loss = total_loss.to(input_device)
        
        return (total_loss, outputs) if return_outputs else total_loss

def setup_agentic_model(ds_config_path="deepspeed_config_resolved.json"):
    model_id = "Qwen/Qwen3.8-27B" 
    
    config, tokenizer = patch_and_load_config(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    
    print("Loading base model in native bfloat16 using ZeRO-3 Hooking...")
    
    # For an 8x A100 environment, loading the full BF16 model via ZeRO-3 Init 
    # directly from the HF Hub using SDPA causes the root process to spike 
    # beyond 400GB RAM during multi-process loading and timeout NCCL.
    # We fix this by bypassing ZeRO-3 Init entirely, and instead relying on 
    # HF's native device_map auto-sharding coupled with PyTorch FSDP or manual splitting.
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        config=config,
        torch_dtype=torch.bfloat16, 
        trust_remote_code=True,
        attn_implementation="sdpa",
        device_map="auto"
    )
    
    base_model.gradient_checkpointing_enable()
    
    # RESERVOIR COMPUTING TRICK:
    # We only apply LoRA to the Prelude (0-11) and Coda (52-63) layers. 
    # The Recurrent block (12-51) is left completely frozen as a dynamical reservoir.
    # This prevents BPTT from exploding our activation memory by saving gradients for 240 unrolled layers!
    target_layers = list(range(0, 12)) + list(range(52, 64))
    
    lora_config = LoraConfig(
        r=64, # Reduced from 128 for stability
        lora_alpha=128,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=target_layers,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    peft_model = get_peft_model(base_model, lora_config)
    
    # 1. We must explicitly enable gradient checkpointing on the PEFT model
    peft_model.gradient_checkpointing_enable()
    
    prelude, recurrent, coda = 12, 40, 12
    
    rdt_model = QwenRDTWrapper(
        base_model=peft_model,
        max_loops=6, 
        prelude_layers=prelude,
        recurrent_layers=recurrent,
        coda_layers=coda,
        friction_weight=0.15 
    )
    
    # We must restrict the visible devices internally so Trainer doesn't wrap in DataParallel
    # os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    
    return rdt_model, tokenizer

def main():
    # If we are doing ZeRO-3 Init we can't use 'auto' batch sizes in deepspeed_config.json 
    # unless HF trainer populates it before Init, which is impossible because HF Trainer
    # isn't created yet! We must dynamically write the correct deepspeed_config.json here.
    # During deepspeed.zero.Init(), DeepSpeed initializes a mock config where world_size is 1
    # because the distributed environment hasn't been initialized yet.
    # Therefore we MUST use "auto" for these values in the json and let HF Trainer inject them later.
    # Since we removed deepspeed= from TrainingArguments and are just letting 
    # ZeRO-3 Init handle the sharding, we don't strictly need HF Trainer to be deepspeed aware.
    # But because deepspeed.zero.Init initializes before the distributed environment is fully active,
    # it thinks world_size=1. We must explicitly set train_batch_size to micro_batch * grad_acc * 1 here.
    import json
    with open("deepspeed_config.json", "r") as f:
        ds_config = json.load(f)
        
    world_size = 1 # DeepSpeed Init sees world size as 1
    micro_batch = 1
    grad_acc = 1 
    train_batch_size = micro_batch * grad_acc * world_size
    
    ds_config["train_batch_size"] = train_batch_size
    ds_config["train_micro_batch_size_per_gpu"] = micro_batch
    ds_config["gradient_accumulation_steps"] = grad_acc
    
    with open("deepspeed_config_resolved.json", "w") as f:
        json.dump(ds_config, f)
        
    # Skip deepspeed.zero.Init during setup, let HF Trainer handle it
    rdt_model, tokenizer = setup_agentic_model("deepspeed_config_resolved.json")
    
    data_path = "agentic_training_data_think.jsonl"
    if os.path.exists(data_path):
        # FIX: We CANNOT load a 25GB JSONL file into memory using Python lists! 
        # DeepSpeed launches 4 parallel processes, which means 4x 100GB+ of python dictionaries,
        # instantly OOMing the system CPU RAM. We must use the `datasets` memory-mapped streaming!
        logger.info(f"Memory-mapping {data_path} via HuggingFace Datasets...")
        hf_dataset = load_dataset("json", data_files=data_path, split="train")
        
        # We pass the memory-mapped HuggingFace dataset to our wrapper 
        # which will extract items lazy-loaded on the fly.
        dataset = AgenticTrajectoryDataset(hf_dataset, tokenizer)
    else:
        raise FileNotFoundError(f"Missing {data_path}")

    # Instead of manual DataLoader loop, we use HF Trainer with DeepSpeed integration
    output_dir = "./qwenrdt-agentic-deepspeed"
    
    # We must remove conflicting args from TrainingArguments when passing a deepspeed config file
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1, # Reduced to prevent backward pass memory spike
        learning_rate=5e-5,
        num_train_epochs=3,
        logging_steps=1,
        save_strategy="steps",
        save_steps=100, 
        save_total_limit=5, 
        report_to="none",
        remove_unused_columns=False,
        fp16=False,
        bf16=True,
    )
    
    trainer = RDTTrainer(
        model=rdt_model,
        args=training_args,
        train_dataset=dataset,
    )

    # Detect last checkpoint to enable seamless pause/resume
    last_checkpoint = None
    if os.path.isdir(output_dir):
        last_checkpoint = get_last_checkpoint(output_dir)
        if last_checkpoint is not None:
            logger.info(f"Detected existing checkpoint at {last_checkpoint}. Resuming training...")

    trainer.train(resume_from_checkpoint=last_checkpoint)

if __name__ == "__main__":
    main()