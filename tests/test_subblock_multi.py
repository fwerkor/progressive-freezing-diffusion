import inspect

from v1.subblock_multi import denoise_multi


def test_multi_commit_exposes_reveal_limit():
    assert 'max_reveal' in inspect.signature(denoise_multi).parameters
