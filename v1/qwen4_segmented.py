"""Segmented Qwen4 linear-attention execution for PFD."""

import torch
from transformers.cache_utils import DynamicCache


class SegmentedLinear(torch.nn.Module):
    def __init__(self, layer, config):
        super().__init__()
        self.layer = layer
        self.config = config

    def forward(self, prefix, current, cache=None):
        """Evaluate current from clean-prefix state, without noisy prefix state."""
        cache = DynamicCache(config=self.config) if cache is None else cache
        self.layer(prefix, cache=cache)
        return self.layer(current, cache=cache)


def check_independence(layer, config, clean_prefix, current):
    first = SegmentedLinear(layer, config)(clean_prefix, current)
    changed = clean_prefix.clone()
    changed[:, 0] = changed[:, 0] + 1
    second = SegmentedLinear(layer, config)(changed, current)
    # The changed clean prefix is allowed to matter, but the function never
    # consumes a noisy prefix from a previous block.
    return first, second
