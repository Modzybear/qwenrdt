from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer
import os
import torch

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

    # Use CPU mapping to avoid OOM when AWQ loads the 62GB model into memory
    # It will swap the active layer it's quantizing to the GPU one by one!
    model = AutoAWQForCausalLM.from_pretrained(
        model_path, 
        safetensors=True,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print("Quantizing model to AWQ...")
    
    # We must restrict the calibration batch size and length to avoid OOM during the forward pass sweeps
    try:
        model.quantize(
            tokenizer, 
            quant_config=quant_config,
            calib_data="Salesforce/wikitext",
            split="test",
            text_column="text",
            export_compatible=True,
            max_calib_seq_len=512, # Extremely short sequence to prevent OOM
            max_calib_samples=16,  # Very few samples so the calibration graph stays small
            dataset_kwargs={"name": "wikitext-2-raw-v1"}
        )
    except TypeError:
        # Fallback for older AWQ versions that don't support dataset_kwargs
        print("Fallback: Using manual dataset loading to bypass kwarg issue...")
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        # Filter empty strings and convert to a plain list of text samples
        texts = [t for t in ds["text"] if t.strip() != ""]
        model.quantize(
            tokenizer,
            quant_config=quant_config,
            calib_data=texts,
            export_compatible=True,
            max_calib_seq_len=512,
            max_calib_samples=16
        )
    
    print(f"Saving quantized model to {quant_path}...")
    os.makedirs(quant_path, exist_ok=True)
    model.save_quantized(quant_path)
    tokenizer.save_pretrained(quant_path)
    
    print("Success! AWQ Quantization complete.")

if __name__ == "__main__":
    main()
