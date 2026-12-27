import torch

from v1.qwen4_state import RecurrentBlockState


def test_recurrent_commit_clones_tensor_state():
    state = RecurrentBlockState()
    value = torch.ones(2)
    state.start(value)
    committed = state.commit()
    value.add_(2)
    assert committed.tolist() == [1, 1]
    assert state.tentative is None
