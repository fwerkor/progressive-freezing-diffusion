import torch

from v1.train_seeded_block import seeded_mask


def test_seeded_block_keeps_start_token():
    mask = seeded_mask(8, 2, 8)
    assert mask.tolist() == [False, False, False, True, True, True, True, True]
