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
        # Segmented linear-only path for validating recurrent state before
        # attaching the full QSA decoder.
        layer = self.model.model.layers[0]
        prefix_hidden = self.model.model.embed_tokens(clean[:, :4])
        current_hidden = self.model.model.embed_tokens(noisy[:, 4:])
        hidden = torch.cat((prefix_hidden, current_hidden), dim=1)
        hidden = hidden.repeat(1, 1, self.config.hc_count)
        hidden, _, _ = layer.attn_hyper_connection(hidden)
        from v1.qwen4_segmented import SegmentedLinear
        hidden = SegmentedLinear(layer.linear_attn, self.config)(
            hidden[:, :4], hidden[:, 4:])
        return self.model.lm_head(hidden)

    def packed_forward(self, noisy, clean, cache=None):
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
    config.vocab_size = 151936
    config.bos_token_id = None
    config.eos_token_id = 151645
    config.pad_token_id = 151645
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
