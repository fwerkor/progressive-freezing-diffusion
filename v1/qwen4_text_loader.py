"""Load Qwen4's text model from a full multimodal BF16 checkpoint."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM

from v1.qwen4_text import text_weight_name


def load_qwen4_text(path, device_map='auto', dtype=torch.bfloat16, include_mtp=False):
    path = Path(path)
    config = AutoConfig.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_config(config.text_config, torch_dtype=dtype)
    index = json.loads((path / 'model.safetensors.index.json').read_text())
    state = {}
    ngram_shards = {}
    for filename in sorted(set(index['weight_map'].values())):
        with safe_open(str(path / filename), framework='pt', device='cpu') as shard:
            for key in shard.keys():
                mapped = text_weight_name(key)
                if mapped is not None and (include_mtp or not mapped.startswith('mtp.')):
                    if '.ngram_embedding.shard_' in mapped:
                        base, shard_index = mapped.rsplit('.ngram_embedding.shard_', 1)
                        index = int(shard_index.split('.')[0])
                        ngram_shards[index] = shard.get_tensor(key)
                        state[base + '.ngram_embedding.weight'] = None
                    else:
                        state[mapped] = shard.get_tensor(key)
    for key, value in list(state.items()):
        if value is None:
            state[key] = torch.cat([ngram_shards[i] for i in sorted(ngram_shards)], dim=0)
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = [key for key in missing if 'mtp' in key]
    if [key for key in missing if key not in allowed_missing] or unexpected:
        raise RuntimeError(f'text checkpoint mismatch: missing={missing[:20]}, unexpected={unexpected[:20]}')
    if device_map is not None:
        from accelerate import dispatch_model
        from accelerate.utils import infer_auto_device_map, get_balanced_memory
        if device_map == 'auto':
            max_memory = get_balanced_memory(
                model, no_split_module_classes=['Qwen4MoeTextDecoderLayer'])
            device_map = infer_auto_device_map(
                model, max_memory=max_memory,
                no_split_module_classes=['Qwen4MoeTextDecoderLayer'])
        model = dispatch_model(model, device_map=device_map)
    return model
