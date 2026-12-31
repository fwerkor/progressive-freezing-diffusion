"""Initialize native Fast-dLLM block diffusion from an AR Qwen2.5 checkpoint."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ar', required=True)
    p.add_argument('--dllm', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mask-token', default='|<MASK>|',
                   help='explicit special mask token; must exist in the AR or dLLM tokenizer')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ['configuration.py', 'modeling.py', 'added_tokens.json',
                 'special_tokens_map.json', 'tokenizer_config.json',
                 'tokenizer.json', 'vocab.json', 'merges.txt', 'chat_template.jinja']:
        source = Path(args.dllm) / name
        if source.exists():
            shutil.copy2(source, args.output / name)
    config = AutoConfig.from_pretrained(args.dllm, trust_remote_code=True,
                                        local_files_only=True)
    ar_config = AutoConfig.from_pretrained(args.ar, local_files_only=True)
    ar_tokenizer = AutoTokenizer.from_pretrained(args.ar, local_files_only=True)
    dllm_tokenizer = AutoTokenizer.from_pretrained(
        args.dllm, trust_remote_code=True, local_files_only=True)
    mask_id = ar_tokenizer.convert_tokens_to_ids(args.mask_token)
    if mask_id is None:
        mask_id = dllm_tokenizer.convert_tokens_to_ids(args.mask_token)
    if mask_id is None or mask_id < 0 or mask_id >= ar_config.vocab_size:
        raise ValueError(f'mask token {args.mask_token!r} is unavailable or outside the AR vocabulary')
    # Keep the mask as a real special token in the saved tokenizer. The old
    # conversion silently left a missing token while decoding with a numeric
    # fallback, making the text/training protocol inconsistent.
    if ar_tokenizer.convert_tokens_to_ids(args.mask_token) is None:
        ar_tokenizer.add_special_tokens({'additional_special_tokens': [args.mask_token]})
    ar_tokenizer.mask_token = args.mask_token
    for name in ['hidden_size', 'intermediate_size', 'num_hidden_layers',
                 'num_attention_heads', 'num_key_value_heads', 'vocab_size',
                 'max_position_embeddings', 'rope_theta', 'rms_norm_eps',
                 'tie_word_embeddings', 'eos_token_id', 'bos_token_id',
                 'pad_token_id', 'max_window_layers']:
        setattr(config, name, getattr(ar_config, name))
    config.architectures = ['Fast_dLLM_QwenForCausalLM']
    config.auto_map = {
        'AutoConfig': 'configuration.Fast_dLLM_QwenConfig',
        'AutoModel': 'modeling.Fast_dLLM_QwenModel',
        'AutoModelForCausalLM': 'modeling.Fast_dLLM_QwenForCausalLM',
    }
    config.layer_types = ['full_attention'] * ar_config.num_hidden_layers
    config.bd_size = 32
    config.pfd_mask_token_id = mask_id
    config.conplemenrary_mask = True
    config.torch_dtype = 'bfloat16'
    config.transformers_version = '4.53.1'
    config.save_pretrained(args.output)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True,
                                             torch_dtype=torch.bfloat16)
    ar = AutoModelForCausalLM.from_pretrained(
        args.ar, local_files_only=True, torch_dtype=torch.bfloat16)
    missing, unexpected = model.load_state_dict(ar.state_dict(), strict=False)
    if missing or unexpected:
        raise RuntimeError(f'AR conversion mismatch: missing={missing}, unexpected={unexpected}')
    config.pfd_mask_token_id = mask_id
    ar_tokenizer.save_pretrained(args.output)
    model.save_pretrained(args.output, safe_serialization=True)
    print(args.output)


if __name__ == '__main__':
    main()
