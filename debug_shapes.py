import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from qwen_rdt_wrapper import QwenRDTWrapper

model_id = "Qwen/Qwen1.5-0.5B"
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)

peft_model = get_peft_model(base_model, lora_config)

rdt = QwenRDTWrapper(peft_model, max_loops=2, prelude_layers=2, recurrent_layers=20, coda_layers=2)

def hook(module, input, output):
    print("q_proj output shape:", output.shape)
    
rdt.core_model.layers[0].self_attn.q_proj.register_forward_hook(hook)

input_ids = torch.randint(0, rdt.config.vocab_size, (2, 128), device=rdt.core_model.device)
try:
    outputs = rdt(input_ids=input_ids)
    print("Success! Loss:", outputs["loss"])
except Exception as e:
    import traceback
    traceback.print_exc()

