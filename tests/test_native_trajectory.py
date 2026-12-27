import torch

from v1.native_trajectory import explicit_packed, remask_duplicate_predictions


def test_explicit_packed_complements_masks_and_labels():
    clean = torch.tensor([[10, 11, 12, 13]])
    masked = torch.tensor([[True, False, True, False]])
    supervised = torch.tensor([[False, True, True, True]])
    packed, labels = explicit_packed(clean, masked, supervised)
    assert packed[:, :4].tolist() == [[10, 11, 151665, 13], [10, 151665, 12, 151665]]
    assert packed[:, 4:].tolist() == clean.repeat(2, 1).tolist()
    assert labels.tolist() == [[-100, -100, 12, -100], [-100, 11, -100, 13]]


def test_duplicate_predictions_are_remasked_per_block():
    noisy = torch.tensor([[151665, 151665, 151665, 151665]])
    logits = torch.zeros(1, 4, 20)
    logits[0, :, 7] = 1
    logits[0, 2:, 8] = 2
    actual, removed = remask_duplicate_predictions(noisy, logits, 151665, 4)
    # Shifted predictions are [7, 7, 7, 8], so only the leftmost 7 remains.
    assert actual.tolist() == [[7, 151665, 151665, 8]]
    assert removed.tolist() == [[False, True, True, False]]


def test_explicit_packed_uses_the_same_mask_id_for_labels():
    clean = torch.tensor([[10, 11, 12]])
    packed, labels = explicit_packed(clean, torch.tensor([[True, False, True]]),
                                     torch.tensor([[True, True, True]]), mask_id=151662)
    assert (packed[:, :3] == 151662).sum() == 3
    assert labels[0, 0] == 10 and labels[0, 2] == 12
    assert labels[0, 1] == -100
