import torch

from v1.decode import RollingDiffusion, remask_duplicate_proposals
from v1.packed import window_layout
from v1.window_unique import unique_unmask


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
    # Packed and rolling now share the same clean-prefix + noisy layout.
    assert torch.equal(packed[0, 0, -width:, :prefix], rolling[0, 0, -width:, :prefix])
    # All four tentative positions attend to one another, not only leftward.
    assert (rolling[0, 0, -width:, -width:] == 0).all()
    # Prompt rows remain causal and cannot read tentative tokens.
    assert (rolling[0, 0, :prefix, prefix:] == -torch.inf).all()


def test_duplicate_proposals_keep_only_leftmost_new_candidate():
    tokens = torch.tensor([[7, 7, 8, 7, 9]])
    eligible = torch.tensor([[True, True, True, True, False]])
    actual, removed = remask_duplicate_proposals(tokens, 0, eligible)
    assert actual.tolist() == [[7, 0, 8, 0, 9]]
    assert removed.tolist() == [[False, True, False, True, False]]


def test_duplicate_constraint_does_not_rewrite_existing_tokens():
    tokens = torch.tensor([[7, 7, 7]])
    actual, removed = remask_duplicate_proposals(
        tokens, 0, torch.tensor([[False, True, True]])
    )
    assert actual.tolist() == [[7, 7, 0]]
    assert removed.tolist() == [[False, False, True]]


def test_fast_dllm_unique_unmask_keeps_progress_and_mask():
    tokens = torch.tensor([[7, 7, 8, 7]])
    scores = torch.tensor([[0.9, 0.8, 0.7, 0.6]])
    mask = torch.tensor([[True, True, True, False]])
    selected = unique_unmask(tokens, scores, mask, threshold=0.5)
    assert selected.tolist() == [[True, False, True, False]]


def test_fast_dllm_unique_unmask_respects_empty_rows_and_fallback():
    tokens = torch.tensor([[7, 7, 8], [7, 7, 8], [7, 7, 8]])
    scores = torch.tensor([[0.9, 0.8, 0.7], [0.9, 0.8, 0.7], [0.9, 0.8, 0.7]])
    mask = torch.tensor([[False, False, False], [False, True, True], [True, True, True]])
    assert unique_unmask(tokens, scores, mask, 0.85).tolist() == [
        [False, False, False], [False, True, False], [True, False, False]
    ]
