"""Copy Fast-dLLM dynamic KV caches for tentative diffusion revisions."""

import torch


def _layers(cache):
    # transformers 4.57+ removed DynamicCache.layers in favor of indexing.
    return cache.layers if hasattr(cache, 'layers') else cache


def clone_cache(cache, device=None):
    """Clone a DynamicCache without sharing mutable KV tensors."""
    if cache is None:
        return None
    from transformers.cache_utils import DynamicCache
    clone = DynamicCache()
    if hasattr(cache, '_seen_tokens'):
        clone._seen_tokens = cache._seen_tokens
    for index, layer in enumerate(_layers(cache)):
        keys = layer.keys if hasattr(layer, 'keys') else layer[0]
        values = layer.values if hasattr(layer, 'values') else layer[1]
        clone.update(keys.detach().clone().to(device),
                     values.detach().clone().to(device), index)
    return clone


def cache_max_difference(first, second):
    """Return the largest tensor difference between two caches."""
    if first is None or second is None:
        return 0.0 if first is second else float('inf')
    differences = []
    for first_layer, second_layer in zip(_layers(first), _layers(second)):
        ak = first_layer.keys if hasattr(first_layer, 'keys') else first_layer[0]
        av = first_layer.values if hasattr(first_layer, 'values') else first_layer[1]
        bk = second_layer.keys if hasattr(second_layer, 'keys') else second_layer[0]
        bv = second_layer.values if hasattr(second_layer, 'values') else second_layer[1]
        differences.extend([(ak - bk).abs().max().item(),
                            (av - bv).abs().max().item()])
    return max(differences, default=0.0)
