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
    tentative[0][0].fill_(9)
    tentative[0][1].fill_(8)
    assert cache_max_difference(cache, committed) == 0
