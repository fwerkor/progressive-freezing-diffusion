"""Load Qwen4's text model from a full multimodal BF16 checkpoint."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

from v1.qwen4_text import text_weight_name


def load_qwen4_text(path, device_map='auto', dtype=torch.bfloat16):
    path = Path(path)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_config(config.text_config, torch_dtype=dtype)
    index = json.loads((path / 'model.safetensors.index.json').read_text())
    state = {}
    for filename in sorted(set(index['weight_map'].values())):
        with safe_open(str(path / filename), framework='pt', device='cpu') as shard:
            for key in shard.keys():
                mapped = text_weight_name(key)
                if mapped is not None:
                    state[mapped] = shard.get_tensor(key)
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = [key for key in missing if 'mtp' in key]
    if [key for key in missing if key not in allowed_missing] or unexpected:
        raise RuntimeError(f'text checkpoint mismatch: missing={missing[:20]}, unexpected={unexpected[:20]}')
    if device_map is not None:
        from accelerate import dispatch_model
        model = dispatch_model(model, device_map=device_map)
    return model
