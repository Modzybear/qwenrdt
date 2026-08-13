import torch
from transformers import AutoModelForCausalLM

def pack_rdt_recurrent_weights(model_id: str, prelude_layers: int = 8, recurrent_layers: int = 24, save_path: str = "./rdt_recurrent_weights.pt"):
    """
    Extracts and concatenates the weights for the recurrent layers of the Qwen MoE model.
    Packs them into a format suitable for direct Triton pointer access.
    """
    print(f"Loading base model from {model_id}...")
    # Load on CPU to avoid OOM during packing
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="cpu",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    def find_qwen2_model(m):
        if hasattr(m, "layers"):
            return m
        if hasattr(m, "model"):
            return find_qwen2_model(m.model)
        if hasattr(m, "base_model"):
            return find_qwen2_model(m.base_model)
        raise Exception("Could not find Qwen2Model")
        
    core_model = find_qwen2_model(model)
    
    recurrent_range = slice(prelude_layers, prelude_layers + recurrent_layers)
    target_layers = core_model.layers[recurrent_range]
    
    print(f"Extracting weights from layers {prelude_layers} to {prelude_layers + recurrent_layers - 1}...")
    
    packed_weights = {
        # Attention
        "q_proj": [],
        "k_proj": [],
        "v_proj": [],
        "o_proj": [],
        
        # LayerNorms
        "input_layernorm": [],
        "post_attention_layernorm": [],
        
        # MoE specific (Qwen2-MoE uses a shared expert and routed experts)
        # These names might vary slightly depending on the exact Qwen MoE config.
        # We'll use standard names and adapt as needed.
        "mlp_gate_proj": [],
        "mlp_up_proj": [],
        "mlp_down_proj": [],
        "moe_gate": [] # The router
    }
    
    # Check if it's MoE or dense.
    is_moe = hasattr(target_layers[0], "mlp") and hasattr(target_layers[0].mlp, "experts")
    if not is_moe:
        # Fallback for standard dense if the model isn't actually MoE
        packed_weights["mlp_gate_proj"] = []
        packed_weights["mlp_up_proj"] = []
        packed_weights["mlp_down_proj"] = []
    
    for i, layer in enumerate(target_layers):
        # Attention
        packed_weights["q_proj"].append(layer.self_attn.q_proj.weight.detach().clone())
        packed_weights["k_proj"].append(layer.self_attn.k_proj.weight.detach().clone())
        packed_weights["v_proj"].append(layer.self_attn.v_proj.weight.detach().clone())
        packed_weights["o_proj"].append(layer.self_attn.o_proj.weight.detach().clone())
        
        # LayerNorms
        packed_weights["input_layernorm"].append(layer.input_layernorm.weight.detach().clone())
        packed_weights["post_attention_layernorm"].append(layer.post_attention_layernorm.weight.detach().clone())
        
        # MLP / MoE
        if is_moe:
            # For MoE, we need to extract the router and the experts.
            # This is complex because experts are a list of MLPs.
            packed_weights["moe_gate"].append(layer.mlp.gate.weight.detach().clone())
            
            # Pack experts: shape (num_experts, hidden_dim, intermediate_dim)
            expert_gate = torch.stack([exp.gate_proj.weight.detach().clone() for exp in layer.mlp.experts])
            expert_up = torch.stack([exp.up_proj.weight.detach().clone() for exp in layer.mlp.experts])
            expert_down = torch.stack([exp.down_proj.weight.detach().clone() for exp in layer.mlp.experts])
            
            packed_weights["mlp_gate_proj"].append(expert_gate)
            packed_weights["mlp_up_proj"].append(expert_up)
            packed_weights["mlp_down_proj"].append(expert_down)
        else:
            packed_weights["mlp_gate_proj"].append(layer.mlp.gate_proj.weight.detach().clone())
            packed_weights["mlp_up_proj"].append(layer.mlp.up_proj.weight.detach().clone())
            packed_weights["mlp_down_proj"].append(layer.mlp.down_proj.weight.detach().clone())

    print("Concatenating weights into contiguous buffers...")
    for key in packed_weights.keys():
        if len(packed_weights[key]) > 0:
            # Stack adds a new dimension at dim 0 (num_layers)
            packed_weights[key] = torch.stack(packed_weights[key])
            print(f"  {key}: {packed_weights[key].shape}")
            
    print(f"Saving packed weights to {save_path}...")
    torch.save(packed_weights, save_path)
    print("Done!")

if __name__ == "__main__":
    pack_rdt_recurrent_weights("./qwenrdt-35b-merged")
