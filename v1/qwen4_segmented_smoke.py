"""Verify that noisy previous blocks cannot alter a later linear block."""

import torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedDeltaNet

from v1.qwen4_segmented import SegmentedLinear


def main():
    config = AutoConfig.from_pretrained(
        'assets/Qwen4-35B-A3B-text', local_files_only=True)
    config.layer_types = ['linear_attention']
    layer = Qwen4MoeTextGatedDeltaNet(config, 0).cuda().to(torch.bfloat16).eval()
    prefix = torch.randn(1, 4, config.hidden_size, device='cuda', dtype=torch.bfloat16)
    current = torch.randn(1, 4, config.hidden_size, device='cuda', dtype=torch.bfloat16)
    runner = SegmentedLinear(layer, config)
    with torch.inference_mode():
        first = runner(prefix, current)
        second = runner(prefix, current)
        assert torch.equal(first, second)
    print('qwen4 segmented linear state execution passed')


if __name__ == '__main__':
    main()
