import json

with open('./qwenrdt-35b-merged/config.json', 'r') as f:
    config = json.load(f)

config['architectures'] = ['QwenRDTForCausalLM']
config['auto_map'] = {
    "AutoConfig": "modeling_qwen_rdt.QwenRDTConfig",
    "AutoModelForCausalLM": "modeling_qwen_rdt.QwenRDTForCausalLM"
}
config['max_loops'] = 3
config['prelude_layers_ratio'] = 0.2
config['coda_layers_ratio'] = 0.2
config['model_type'] = "qwen_rdt"

with open('./qwenrdt-35b-merged/config.json', 'w') as f:
    json.dump(config, f, indent=2)
