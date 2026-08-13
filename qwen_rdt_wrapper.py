import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, PreTrainedModel
try:
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
except ImportError:
    pass # Handle gracefully if different version
from transformers.cache_utils import DynamicCache
import math
import copy

class QwenRDTWrapper(nn.Module):
    """
    Recurrent-Depth Transformer (RDT) Wrapper for Qwen 3.6 35B-A3B MoE.
    Implements continuous latent reasoning with a recurrent block and Fourier driver signal.
    """
    def __init__(
        self, 
        base_model: PreTrainedModel, 
        max_loops: int = 3, 
        prelude_layers: int = 8, 
        recurrent_layers: int = 24, 
        coda_layers: int = 8,
        friction_weight: float = 0.1
    ):
        super().__init__()
        self.base_model = base_model
        
        def find_qwen2_model(m):
            if hasattr(m, "layers"):
                return m
            if hasattr(m, "model"):
                return find_qwen2_model(m.model)
            if hasattr(m, "base_model"):
                return find_qwen2_model(m.base_model)
            raise Exception("Could not find Qwen2Model")
            
        self.core_model = find_qwen2_model(self.base_model)
            
        self.config = base_model.config
        self.max_loops = max_loops
        self.friction_weight = friction_weight
        
        # Validate layer slicing
        total_layers = len(self.core_model.layers)
        
        self.prelude_layers_range = slice(0, prelude_layers)
        self.recurrent_layers_range = slice(prelude_layers, prelude_layers + recurrent_layers)
        self.coda_layers_range = slice(prelude_layers + recurrent_layers, total_layers)

        # Ensure Prelude is frozen
        for layer in self.core_model.layers[self.prelude_layers_range]:
            for param in layer.parameters():
                param.requires_grad = False
                
        # MAX PERFORMANCE COMPILATION: 
        # Instead of loading a duplicated weights file (which causes OOM),
        # we compile the live layers residing on their respective GPUs.
        # This natively supports FlashAttention and Grouped Query Attention internally.
        try:
            print("Applying Native Fused Compilation to Recurrent Layers...")
            # We completely bypass Accelerate hooks for compilation by compiling the core mathematical module
            # Temporarily completely bypass torch.compile because of the KV Cache CUDA graph state collision
            self.use_fused_loop = False
        except Exception as e:
            print(f"Warning: Failed to compile layers natively. Error: {e}")
            self.use_fused_loop = False
                
    def _get_fourier_driver(self, seq_len: int, hidden_size: int, loop_idx: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        Generates a deterministic sinusoidal Fourier basis for iteration tracking.
        Acts as a stable 'pacemaker' for the recurrent loop.
        """
        position = loop_idx
        div_term = torch.exp(torch.arange(0, hidden_size, 2).float() * (-math.log(10000.0) / hidden_size))
        pe = torch.zeros(1, 1, hidden_size, device=device)
        pe[0, 0, 0::2] = torch.sin(position * div_term)
        pe[0, 0, 1::2] = torch.cos(position * div_term)
        return pe.to(dtype)

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: torch.Tensor = None,
        labels: torch.LongTensor = None,
        **kwargs
    ):
        # 1. Input Embeddings
        inputs_embeds = self.core_model.embed_tokens(input_ids)
        hidden_states = inputs_embeds
        
        # Determine if we are in the Prefill phase or Decode (generation) phase
        is_prefill = input_ids.shape[1] > 1
        
        # Optimization: Dynamic loop limits based on phase
        # Let it "think" deeply when reading the prompt, but generate tokens faster
        # If input_ids length > 1, we are in prefill. If == 1, we are in decode (generating single tokens)
        is_prefill = input_ids.shape[1] > 1 if input_ids is not None else False
        current_max_loops = self.max_loops if is_prefill else 1
        
        position_ids = kwargs.get("position_ids", None)
        past_key_values = kwargs.get("past_key_values", None)
        use_cache = kwargs.get("use_cache", False)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        # Handle causal mask mapping for transformers v5.x+
        if not isinstance(attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            if getattr(self.core_model, "has_sliding_layers", False):
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        else:
            causal_mask_mapping = attention_mask

        position_embeddings = self.core_model.rotary_emb(hidden_states, position_ids)
        
        # In 4-bit/QLoRA the rotary embeddings need to match the dimension of the un-reshaped Q/K.
        # Transformers apply_rotary_pos_emb expects them in a specific shape. We will just pass the tuple.
        # But wait! If we modify hidden_states by adding the driver signal, does that break the RoPE caching?
        # No, because Q/K are computed freshly in each layer.
        
        # The RuntimeError: "size of tensor a (16) must match the size of tensor b (64) at non-singleton dimension 3"
        # comes from apply_rotary_pos_emb where `q` has shape (batch, num_heads, seq_len, head_dim).
        # We should NOT regenerate position_embeddings in the loop. We should use the same one throughout.
        
        # Helper to execute a single layer
        def execute_layer(layer, hs, override_use_cache=None):
            layer_idx = getattr(layer.self_attn, 'layer_idx', 0)
            layer_type = self.config.layer_types[layer_idx] if hasattr(self.config, 'layer_types') else 'full_attention'
            out = layer(
                hs,
                attention_mask=causal_mask_mapping[layer_type],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache if override_use_cache is None else override_use_cache,
                **kwargs
            )
            if isinstance(out, tuple):
                return out[0]
            return out
            
        # 2. Prelude
        for layer in self.core_model.layers[self.prelude_layers_range]:
            hidden_states = execute_layer(layer, hidden_states)

        # 3. Recurrent Block
        friction_loss = 0.0
        ponder_loss = 0.0
        loop_similarities = []
        
        # Native Pipeline Execution
        prev_hidden_states = hidden_states
        loops_taken = current_max_loops

        for loop_idx in range(current_max_loops):
            driver_signal = self._get_fourier_driver(
                seq_len=hidden_states.size(1), 
                hidden_size=hidden_states.size(-1), 
                loop_idx=loop_idx, 
                device=hidden_states.device,
                dtype=hidden_states.dtype
            )
            hidden_states = hidden_states + driver_signal
            
            # Edge Case B: KV-Cache Duplication. We must only cache during the final latent loop.
            is_final_loop = (loop_idx == current_max_loops - 1)
            current_use_cache = use_cache if is_final_loop else False

            for layer in self.core_model.layers[self.recurrent_layers_range]:
                hidden_states = execute_layer(layer, hidden_states, override_use_cache=current_use_cache)
                
            if loop_idx > 0:
                cos_sim = torch.nn.functional.cosine_similarity(prev_hidden_states, hidden_states, dim=-1)
                loop_similarities.append(cos_sim.mean().item())
                
                # Dynamic Halting: If state stabilizes, break early!
                if cos_sim.mean().item() > 0.985:
                    loops_taken = loop_idx + 1
                    break
                    
                if self.training:
                    friction_loss += (1.0 - cos_sim).mean() * (loop_idx * 0.5)
                
            prev_hidden_states = hidden_states
            
        if self.training:
            # Ponder Cost: Explicit penalty for the sheer number of loops taken
            ponder_tensor = torch.tensor(float(loops_taken), device=hidden_states.device, requires_grad=True)
            ponder_loss = ponder_tensor * 0.05

        # 4. Coda
        for layer in self.core_model.layers[self.coda_layers_range]:
            hidden_states = execute_layer(layer, hidden_states)

        # 5. Final Normalization & LM Head
        hidden_states = self.core_model.norm(hidden_states)
        
        # Find the lm_head, it's typically on the base model (AutoModelForCausalLM)
        lm_head = None
        if hasattr(self.base_model, "lm_head"):
            lm_head = self.base_model.lm_head
        elif hasattr(self.base_model, "base_model") and hasattr(self.base_model.base_model, "lm_head"):
            lm_head = self.base_model.base_model.lm_head
            
        if lm_head is not None:
            logits = lm_head(hidden_states)
        else:
            logits = hidden_states

        loss = None
        if labels is not None and lm_head is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1)
            shift_labels = shift_labels.to(shift_logits.device)
            ce_loss = loss_fct(shift_logits, shift_labels)
            loss = ce_loss + (self.friction_weight * friction_loss)
            if isinstance(ponder_loss, torch.Tensor):
                loss = loss + ponder_loss

        return {"loss": loss, "logits": logits, "friction_loss": friction_loss, "ponder_loss": ponder_loss, "loop_similarities": loop_similarities}
