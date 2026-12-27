import torch

from v1.qwen4_qsa import pfd_qsa_topk


def test_qwen4_pfd_topk_noisy_visibility():
    indices = pfd_qsa_topk(8, 4)
    assert indices[0, 1, :4].tolist() == [0, 1, 2, 3]
    assert (indices[0, 1, 4:] == -1).all()
    assert indices[0, 5, :8].tolist() == [8, 9, 10, 11, 4, 5, 6, 7]
    assert indices[0, 0, :4].tolist() == [0, 1, 2, 3]


def test_qwen4_pfd_topk_clean_visibility():
    indices = pfd_qsa_topk(8, 4)
    assert indices[0, 8 + 3, :4].tolist() == [8, 9, 10, 11]
    assert (indices[0, 8 + 3, 4:] == -1).all()
