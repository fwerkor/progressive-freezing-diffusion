"""Copy Fast-dLLM dynamic KV caches for tentative diffusion revisions."""

import torch


def clone_cache(cache, device=None):
    """Clone a DynamicCache without sharing mutable KV tensors."""
    if cache is None:
        return None
    from transformers.cache_utils import DynamicCache
    clone = DynamicCache()
    for index, layer in enumerate(cache.layers):
        clone.update(layer.keys.clone().to(device), layer.values.clone().to(device), index)
    return clone


def cache_max_difference(first, second):
    """Return the largest tensor difference between two caches."""
    if first is None or second is None:
        return 0.0 if first is second else float('inf')
    differences = []
    for first_layer, second_layer in zip(first.layers, second.layers):
        ak, av, bk, bv = first_layer.keys, first_layer.values, second_layer.keys, second_layer.values
        differences.extend([(ak - bk).abs().max().item(),
                            (av - bv).abs().max().item()])
    return max(differences, default=0.0)
