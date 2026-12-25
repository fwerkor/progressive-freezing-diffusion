import torch

from v1.decode import RollingDiffusion
from v1.packed import window_layout


class Config:
    pfd_shift = False


class Model:
    config = Config()
    dtype = torch.float32


def test_rolling_window_visibility_matches_packed_training():
    prefix, width = 5, 4
    length = prefix + width
    _, packed = window_layout(prefix, 1, width, torch.device("cpu"))
    rolling = RollingDiffusion(Model()).attention_bias(length, prefix, torch.device("cpu"))
    # Packed layout keeps clean target positions as well as appended noisy
    # copies; compare the corresponding noisy queries and clean+noisy keys.
    assert torch.equal(packed[0, 0, length:, :prefix], rolling[0, 0, -width:, :prefix])
    # All four tentative positions attend to one another, not only leftward.
    assert (rolling[0, 0, -width:, -width:] == 0).all()
    # Prompt rows remain causal and cannot read tentative tokens.
    assert (rolling[0, 0, :prefix, prefix:] == -torch.inf).all()
