"""Explicit Fast-dLLM packed states for on-policy pure diffusion training."""

import torch


def explicit_packed(clean, masked, supervised, mask_id=151665):
    """Construct native noisy/clean streams without resampling the mask.

    masked marks positions hidden in the primary view. supervised marks the
    response region eligible for loss. The complementary view hides the
    complementary subset of the supervised region.
    """
    primary = clean.clone()
    primary[masked & supervised] = mask_id
    complement = clean.clone()
    complement[(~masked) & supervised] = mask_id
    noisy = torch.cat((primary, complement), dim=0)
    packed = torch.cat((noisy, clean.repeat(2, 1)), dim=1)
    labels = clean.repeat(2, 1).clone()
    labels[noisy != mask_id] = -100
    return packed, labels


def remask_duplicate_predictions(noisy, logits, mask_id, block_size):
    """Apply window-unique to new predictions in native shifted coordinates."""
    shift = torch.cat((logits[:, :1], logits[:, :-1]), dim=1)
    choice = shift.argmax(-1)
    candidate = torch.where(noisy == mask_id, choice, noisy)
    same = candidate[:, :, None] == candidate[:, None, :]
    earlier = torch.ones(
        (noisy.shape[1], noisy.shape[1]), dtype=torch.bool, device=noisy.device
    ).tril(-1)
    block = torch.arange(noisy.shape[1], device=noisy.device) // block_size
    same_block = block[:, None] == block[None, :]
    duplicate = (same & earlier[None] & same_block[None]).any(-1)
    duplicate &= noisy == mask_id
    return torch.where(duplicate, mask_id, candidate), duplicate
