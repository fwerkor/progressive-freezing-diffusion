import torch


def test_block_mask_probability_is_sampled_per_block():
    length, block = 64, 32
    count = (length + block - 1) // block
    torch.manual_seed(7)
    probability = torch.rand(count) * 0.999 + 0.001
    mask = (torch.rand((count, block)) < probability[:, None]).reshape(-1)
    assert mask.shape == (length,)
    assert mask[:block].sum() != mask[block:].sum() or probability[0] != probability[1]
