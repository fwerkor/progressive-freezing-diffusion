import torch
from transformers.cache_utils import DynamicCache

from v1.cache_isolation import cache_max_difference, clone_cache


def test_tentative_cache_does_not_modify_committed_cache():
    cache = DynamicCache()
    key = torch.randn(1, 1, 4, 2)
    value = torch.randn(1, 1, 4, 2)
    cache.update(key, value, 0)
    committed = clone_cache(cache)
    tentative = clone_cache(committed)
    assert tentative.get_seq_length() == cache.get_seq_length()
    from v1.cache_isolation import _layers
    assert _layers(tentative)[0].keys is not _layers(cache)[0].keys
    _layers(tentative)[0].keys.fill_(9)
    _layers(tentative)[0].values.fill_(8)
    assert cache_max_difference(cache, committed) == 0
    assert cache_max_difference(cache, tentative) > 0
    assert _layers(cache)[0].keys.max().item() != 9
