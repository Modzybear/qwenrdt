from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
import os

def main():
    model_path = "./qwenrdt-35b-merged"
    quant_path = "./qwenrdt-35b-awq"
    
    print(f"Loading merged 16-bit model from {model_path}...")
    
    quant_config = {
        "zero_point": True,
        "q_group_size": 128,
        "w_bit": 4,
        "version": "GEMM"
    }

    # Trick AutoAWQ into thinking it's a standard Qwen2 model so it maps the correct quantization modules
    import json
    config_path = os.path.join(model_path, "config.json")
    with open(config_path, "r") as f:
        config_data = json.load(f)
        
    original_model_type = config_data.get("model_type", "")
    config_data["model_type"] = "qwen2"
    
    with open(config_path, "w") as f:
        json.dump(config_data, f)
        
    try:
        # Load model
        model = AutoAWQForCausalLM.from_pretrained(
            model_path, 
            trust_remote_code=True,
            safetensors=True
        )
    finally:
        # Restore original model type
        config_data["model_type"] = original_model_type
        with open(config_path, "w") as f:
            json.dump(config_data, f)
    
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    print("Quantizing model to AWQ (This will take a while)...")
    # AWQ calibration usually requires some text to measure activation scales.
    # The default text is wikitext, which AWQ handles automatically if no dataset is provided,
    # but providing it explicitly is safer.
    model.quantize(tokenizer, quant_config=quant_config)
    
    print(f"Saving quantized model to {quant_path}...")
    os.makedirs(quant_path, exist_ok=True)
    model.save_quantized(quant_path)
    tokenizer.save_pretrained(quant_path)
    
    print("Success! AWQ Quantization complete.")

if __name__ == "__main__":
    main()
