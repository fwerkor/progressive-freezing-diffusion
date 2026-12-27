import torch

from v1.native_trajectory import explicit_packed


def test_noisy_prefix_is_context_not_target():
    clean = torch.arange(8).view(1, 8)
    noisy = torch.full((1, 8), 151665)
    noisy[:, :3] = torch.tensor([[20, 21, 22]])
    supervised = noisy == 151665
    packed, labels = explicit_packed(clean, supervised, supervised, mask_id=151665)
    packed[:1, :8] = noisy
    assert torch.equal(packed[0, :3], noisy[0, :3])
    assert (labels[:, :3] == -100).all()
    assert int(supervised.sum()) == 5
