"""A small Qwen4 hybrid-attention PFD training prototype."""

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from v1.qwen4_qsa import pfd_qsa_topk
from v1.qwen4_state import Qwen4StateStack


class Qwen4TinyPFD(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
        self.config = config
        self.block = 4

    def install(self, length):
        for layer in self.model.model.layers:
            if layer.layer_type != 'linear_attention':
                layer.self_attn.indexer = _Indexer(length, self.block)

    def forward(self, noisy, clean, cache=None):
        ids = torch.cat((noisy, clean), dim=1)
        return self.model(input_ids=ids, cache=cache, use_cache=cache is not None).logits


class _Indexer(torch.nn.Module):
    def __init__(self, length, block):
        super().__init__()
        self.length, self.block = length, block

    def forward(self, hidden_states, position_embeddings, attention_mask,
                cache=None, **kwargs):
        return pfd_qsa_topk(self.length, self.block, device=hidden_states.device)


def tiny_config():
    config = AutoConfig.from_pretrained(
        'assets/Qwen4-35B-A3B-text', local_files_only=True)
    config.num_hidden_layers = 2
    config.layer_types = ['linear_attention', 'indexed_attention']
    config.ple_layer_ids = []
    config.vocab_size = 4096
    config.num_experts = 16
    config.num_experts_per_tok = 2
    return config


def main():
    model = Qwen4TinyPFD(tiny_config()).cuda()
    model.install(8)
    noisy = torch.randint(0, 4095, (1, 8), device='cuda')
    clean = torch.randint(0, 4095, (1, 8), device='cuda')
    with torch.inference_mode():
        output = model(noisy, clean)
    print('qwen4 hybrid PFD forward', output.shape)


if __name__ == '__main__':
    main()
