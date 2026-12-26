import torch

from v1.qwen4_block import qwen4_block_visibility


def test_qwen4_noisy_block_is_bidirectional_and_block_causal():
    allow = qwen4_block_visibility(8, 4)
    assert allow[1, 0:4].all()
    assert not allow[1, 4:8].any()
    assert allow[5, 0:4].all()
    assert allow[5, 4:8].all()


def test_qwen4_clean_stream_is_causal_and_noisy_has_no_clean_target():
    allow = qwen4_block_visibility(8, 4)
    assert not allow[0, 8:12].any()
    assert allow[8 + 3, 8:8 + 4].all()
    assert not allow[8 + 3, 8 + 4:].any()
    assert not allow[4, 12:16].any()
