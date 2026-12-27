"""Qwen4 packed sparse-attention PFD smoke test."""

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from v1.qwen4_qsa import pfd_qsa_topk


class Indexer(torch.nn.Module):
    def __init__(self, length, block):
        super().__init__()
        self.length, self.block = length, block

    def forward(self, hidden_states, position_embeddings, attention_mask,
                cache=None, **kwargs):
        return pfd_qsa_topk(self.length, self.block, device=hidden_states.device)


def main():
    config = AutoConfig.from_pretrained(
        'assets/Qwen4-35B-A3B-text', local_files_only=True)
    config.num_hidden_layers = 1
    config.layer_types = ['indexed_attention']
    config.ple_layer_ids = []
    config.vocab_size = 4096
    config.num_experts = 16
    config.num_experts_per_tok = 2
    model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).cuda().eval()
    model.model.layers[0].self_attn.indexer = Indexer(8, 4)
    ids = torch.randint(0, 4095, (1, 16), device='cuda')
    with torch.inference_mode():
        original = model(ids, use_cache=False).logits
        future = ids.clone()
        future[:, 12:] = torch.randint(0, 4095, (1, 4), device='cuda')
        changed = model(future, use_cache=False).logits
        # Noisy queries in the first block cannot see clean future tokens.
        assert torch.equal(original[:, :4], changed[:, :4])
        # Changing a noisy token in its own block affects another noisy query.
        noisy = ids.clone()
        noisy[:, 1] = (noisy[:, 1] + 1) % 4096
        changed = model(noisy, use_cache=False).logits
        assert not torch.equal(original[:, 3], changed[:, 3])
    print('qwen4 packed sparse-attention PFD smoke passed')


if __name__ == '__main__':
    main()
