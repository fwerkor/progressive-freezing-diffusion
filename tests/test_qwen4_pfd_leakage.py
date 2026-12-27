import torch
import pytest

from v1.qwen4_tiny_pfd import Qwen4TinyPFD, tiny_config
from v1.qwen4_two_layer import forward_two_layer


def test_clean_future_does_not_change_noisy_current_logits():
    torch.manual_seed(0)
    model = Qwen4TinyPFD(tiny_config()).cuda().eval()
    model.install(8)
    clean = torch.randint(0, 4095, (1, 8), device='cuda')
    noisy = clean.clone()
    noisy[:, 4:] = 4095
    with torch.inference_mode():
        before = forward_two_layer(model.model, noisy, clean, model.config)
        clean[:, 4:] = torch.randint(0, 4095, (1, 4), device='cuda')
        after = forward_two_layer(model.model, noisy, clean, model.config)
    assert torch.allclose(before[:, 4:8], after[:, 4:8], atol=0, rtol=0)


def test_noisy_current_is_conditioned_on_noisy_tokens():
    torch.manual_seed(1)
    model = Qwen4TinyPFD(tiny_config()).cuda().eval()
    model.install(8)
    clean = torch.randint(0, 4095, (1, 8), device='cuda')
    noisy = clean.clone()
    noisy[:, 4:] = 4095
    with torch.inference_mode():
        before = forward_two_layer(model.model, noisy, clean, model.config)
        noisy[:, 4:] = torch.randint(0, 4095, (1, 4), device='cuda')
        after = forward_two_layer(model.model, noisy, clean, model.config)
    assert not torch.allclose(before[:, 4:8], after[:, 4:8])
