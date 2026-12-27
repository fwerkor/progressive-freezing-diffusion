import torch

from v1.subblock_conservative import denoise_conservative


class Dummy:
    def __init__(self):
        self.config = type('Config', (), {'pfd_mask_token_id': 151665})()


def test_prompt_offset_is_respected_by_conservative_signature():
    import inspect
    parameters = inspect.signature(denoise_conservative).parameters
    assert 'prompt_length' in parameters
    assert 'active_end' in parameters
    assert 'consistency_threshold' not in parameters
