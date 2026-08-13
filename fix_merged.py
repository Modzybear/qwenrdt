import json
import os

model_path = "./qwenrdt-35b-merged"

with open(os.path.join(model_path, "config.json"), "r") as f:
    config = json.load(f)

if "quantization_config" in config:
    del config["quantization_config"]

with open(os.path.join(model_path, "config.json"), "w") as f:
    json.dump(config, f)
