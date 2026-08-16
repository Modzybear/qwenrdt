import json
import torch
from transformers import AutoConfig, AutoTokenizer

def patch_and_load_config(model_id: str):
    """
    Qwen 3.8 models nest their actual vocab_size inside a `text_config` dictionary.
    This causes older transformers/custom setups to initialize the model with the 
    default (incorrect) vocab size of ~151k. 
    When token IDs > 151k are passed, it triggers `CUDA error: device-side assert triggered`.
    
    This function hoists the nested config to the root level.
    """
    print(f"Loading and patching AutoConfig for {model_id}...")
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    
    # 1. Hoist vocab_size
    if hasattr(config, "text_config"):
        # Access as an object attribute first, then dict
        if hasattr(config.text_config, "vocab_size"):
            actual_vocab = config.text_config.vocab_size
        elif isinstance(config.text_config, dict) and "vocab_size" in config.text_config:
            actual_vocab = config.text_config["vocab_size"]
        else:
            actual_vocab = 248320 # Fallback based on docs
            
        print(f"Discovered/Setting vocab_size: {actual_vocab}. Hoisting to root.")
        setattr(config, "vocab_size", actual_vocab)
            
    # 2. Add Thinking Tokens if they are missing
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    # The models pad up to 248,320. We will manually ensure the <think> tokens are recognized.
    special_tokens = ["<think>", "</think>"]
    num_added = tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    
    if num_added > 0:
        print(f"Added {num_added} special thinking tokens to the tokenizer.")
        # If we added tokens, we theoretically need to resize the embedding layer.
        # But Qwen 3.8 already padded to 248,320, which has plenty of empty space.
        
    return config, tokenizer

if __name__ == "__main__":
    c, t = patch_and_load_config("Qwen/Qwen3.8-27B")
    print("Config patched successfully.")
    print("Vocab size:", c.vocab_size)
    print("Tokenizer think token:", t.encode("<think>"))
