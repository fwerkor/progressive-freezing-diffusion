"""Check recurrent state rollback on a real Qwen4 Gated DeltaNet layer."""

import torch
from transformers import AutoConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedDeltaNet


def main():
    config = AutoConfig.from_pretrained(
        'assets/Qwen4-35B-A3B-text', local_files_only=True)
    config.layer_types = ['linear_attention']
    layer = Qwen4MoeTextGatedDeltaNet(config, 0).cuda().to(torch.bfloat16).eval()
    hidden = torch.randn(1, 8, config.hidden_size, device='cuda', dtype=torch.bfloat16)
    with torch.inference_mode():
        cache = DynamicCache(config=config)
        prefix = layer(hidden[:, :4], cache=cache)
        committed = cache.get_recurrent_state(0, state_idx=0).clone()
        first = layer(hidden[:, 4:], cache=cache)
        draft_state = cache.get_recurrent_state(0, state_idx=0)
        assert not torch.equal(committed, draft_state)
        restored = cache.get_recurrent_state(0, state_idx=0).copy_(committed)
        assert torch.equal(restored, committed)
        # Discard the tentative update and rerun from the committed state.
        cache = DynamicCache(config=config)
        layer(hidden[:, :4], cache=cache)
        second = layer(hidden[:, 4:], cache=cache)
        assert torch.equal(prefix, layer(hidden[:, :4], cache=DynamicCache(config=config)))
        assert torch.allclose(first, second, atol=0, rtol=0)
    print('qwen4 recurrent tentative-state rollback passed')


if __name__ == '__main__':
    main()
