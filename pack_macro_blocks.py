import torch
from transformers import AutoModelForCausalLM
import os

def pack_moe_macro_blocks(model_id: str, prelude_layers: int = 16, recurrent_layers: int = 12, save_path: str = "./qwen3.6_macro_blocks.pt"):
    """
    Extracts the weights for the recurrent layers of Qwen3.6-35B-A3B.
    Chunks them into Macro-Blocks (3x DeltaNet + 1x Attention) and 
    stacks the 256 MoE experts for Token-Sorted Triton execution.
    """
    print(f"Loading Qwen3.6 base model from {model_id}...")
    
    # We load in CPU memory to avoid VRAM exhaustion during tensor slicing
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="cpu",
        torch_dtype=torch.float16,
        trust_remote_code=True
    )
    
    core_model = model.model
    
    recurrent_range = slice(prelude_layers, prelude_layers + recurrent_layers)
    target_layers = core_model.layers[recurrent_range]
    
    print(f"Extracting weights from layers {prelude_layers} to {prelude_layers + recurrent_layers - 1}...")
    
    macro_block_size = 4
    num_blocks = len(target_layers) // macro_block_size
    
    print(f"Detected {num_blocks} Macro-Blocks.")
    
    packed_blocks = []
    
    for block_idx in range(num_blocks):
        block_weights = {
            "deltanets": [],
            "attention": None,
            "moe": []
        }
        
        # A Macro block is Layers [i, i+1, i+2, i+3]
        for layer_offset in range(macro_block_size):
            layer_idx = (block_idx * macro_block_size) + layer_offset
            layer = target_layers[layer_idx]
            
            # 1. Attention / DeltaNet Extraction
            # In Qwen3.6, DeltaNet uses a different projection architecture than standard Attention
            if hasattr(layer, "self_attn"):
                # Handle Gated Attention (the 4th layer in the block)
                attn = layer.self_attn
                block_weights["attention"] = {
                    "q_proj": attn.q_proj.weight.detach().clone(),
                    "k_proj": attn.k_proj.weight.detach().clone(),
                    "v_proj": attn.v_proj.weight.detach().clone(),
                    "o_proj": attn.o_proj.weight.detach().clone(),
                    "input_layernorm": layer.input_layernorm.weight.detach().clone(),
                    "post_attention_layernorm": layer.post_attention_layernorm.weight.detach().clone()
                }
            elif hasattr(layer, "delta_net") or hasattr(layer, "linear_attn"):
                # Handle DeltaNet (the first 3 layers)
                # Note: The exact attribute names depend on the custom modeling file. 
                # We dynamically extract the projections.
                proj_layer = layer.delta_net if hasattr(layer, "delta_net") else layer.linear_attn
                block_weights["deltanets"].append({
                    # Extract whatever linear projections exist in the custom DeltaNet block
                    name: param.detach().clone() for name, param in proj_layer.named_parameters() if "weight" in name
                })
                
            # 2. MoE Extraction
            moe_data = {
                "router_gate": layer.mlp.gate.weight.detach().clone(),
                # The Shared Expert
                "shared_gate_proj": layer.mlp.shared_expert.gate_proj.weight.detach().clone(),
                "shared_up_proj": layer.mlp.shared_expert.up_proj.weight.detach().clone(),
                "shared_down_proj": layer.mlp.shared_expert.down_proj.weight.detach().clone(),
            }
            
            # The 256 Routed Experts
            # Hugging Face MoE blocks can store experts differently.
            if isinstance(layer.mlp.experts, torch.nn.ModuleList):
                expert_gate = torch.stack([exp.gate_proj.weight.detach().clone() for exp in layer.mlp.experts])
                expert_up = torch.stack([exp.up_proj.weight.detach().clone() for exp in layer.mlp.experts])
                expert_down = torch.stack([exp.down_proj.weight.detach().clone() for exp in layer.mlp.experts])
            else:
                # Qwen3.6 fuses the gate and up projections into a single gate_up_proj tensor for memory efficiency
                # The parameter itself might directly be the weight depending on the model implementation
                if hasattr(layer.mlp.experts.gate_up_proj, "weight"):
                    expert_gate_up = layer.mlp.experts.gate_up_proj.weight.detach().clone()
                else:
                    expert_gate_up = layer.mlp.experts.gate_up_proj.detach().clone()
                    
                # Split the fused gate and up back into distinct matrices for the Triton kernel
                # shape is typically [num_experts * 2 * intermediate_size, hidden_dim]
                intermediate_dim = expert_gate_up.shape[0] // (256 * 2) 
                
                expert_gate_up = expert_gate_up.view(256, 2, -1, expert_gate_up.shape[-1])
                expert_gate = expert_gate_up[:, 0, :, :]
                expert_up = expert_gate_up[:, 1, :, :]
                
                if hasattr(layer.mlp.experts.down_proj, "weight"):
                    down_proj_weight = layer.mlp.experts.down_proj.weight.detach().clone()
                else:
                    down_proj_weight = layer.mlp.experts.down_proj.detach().clone()
                expert_down = down_proj_weight.view(256, -1, down_proj_weight.shape[-1])
            
            moe_data["experts"] = {
                "gate_proj": expert_gate,
                "up_proj": expert_up,
                "down_proj": expert_down
            }
            
            block_weights["moe"].append(moe_data)
            
        packed_blocks.append(block_weights)
        print(f"  Packed Block {block_idx+1}/{num_blocks} (256 Experts Stacked: {expert_gate.shape})")

    print(f"Saving packed blocks to {save_path}...")
    torch.save(packed_blocks, save_path)
    print("Done!")

if __name__ == "__main__":
    # Ensure environment has enough RAM to hold the model before saving
    pack_moe_macro_blocks("Qwen/Qwen3.6-35B-A3B")
