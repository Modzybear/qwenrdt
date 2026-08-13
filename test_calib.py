from datasets import load_dataset
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
texts = ds["text"]
texts = [t for t in texts if t.strip() != ""]
print(f"Loaded {len(texts)} samples")
