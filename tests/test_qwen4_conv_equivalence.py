import torch
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedDeltaNet

from v1.qwen4_differentiable_delta import delta_with_state


def test_segmented_delta_matches_continuous_clean_forward():
    config = AutoConfig.from_pretrained(
        'assets/Qwen4-35B-A3B-text', local_files_only=True)
    config.layer_types = ['linear_attention']
    layer = Qwen4MoeTextGatedDeltaNet(config, 0).cuda().to(torch.bfloat16).eval()
    hidden = torch.randn(1, 8, 2048, device='cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        prefix, state, conv = delta_with_state(layer, hidden[:, :4])
        current, _, _ = delta_with_state(
            layer, hidden[:, 4:], state, conv_prefix=conv)
        reference = layer(hidden)
    assert torch.equal(torch.cat((prefix, current), dim=1), reference)
