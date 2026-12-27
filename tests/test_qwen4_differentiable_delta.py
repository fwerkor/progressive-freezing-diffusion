import torch

from v1.qwen4_tiny_pfd import Qwen4TinyPFD, tiny_config
from v1.qwen4_two_layer import forward_two_layer


def test_qwen4_differentiable_prefix_has_gradient():
    model = Qwen4TinyPFD(tiny_config()).cuda().train()
    model.install(8)
    clean = torch.randint(0, 4095, (1, 8), device='cuda')
    noisy = clean.clone()
    noisy[:, 4:] = 151662
    logits = forward_two_layer(model.model, noisy, clean, model.config)
    logits[:, :7].float().mean().backward()
    grads = [p.grad for p in model.model.model.layers[0].linear_attn.parameters()]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)


def test_qwen4_noisy_prefix_does_not_condition_current_block():
    model = Qwen4TinyPFD(tiny_config()).cuda().eval()
    model.install(8)
    clean = torch.randint(0, 4095, (1, 8), device='cuda')
    noisy = clean.clone()
    noisy[:, 2:6] = 151662
    with torch.inference_mode():
        before = forward_two_layer(model.model, noisy, clean, model.config)
        noisy[:, 2:4] = torch.randint(0, 4095, (1, 2), device='cuda')
        after = forward_two_layer(model.model, noisy, clean, model.config)
    assert torch.equal(before, after)


def test_qwen4_current_uses_clean_ssm_not_noisy_ssm():
    model = Qwen4TinyPFD(tiny_config()).cuda().eval()
    model.install(8)
    clean = torch.randint(0, 4095, (1, 8), device='cuda')
    noisy = clean.clone()
    noisy[:, 4:] = 151662
    with torch.inference_mode():
        before = forward_two_layer(model.model, noisy, clean, model.config)
        clean[:, :4] = torch.randint(0, 4095, (1, 4), device='cuda')
        after = forward_two_layer(model.model, noisy, clean, model.config)
    assert not torch.equal(before, after)
