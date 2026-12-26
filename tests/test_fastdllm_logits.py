import torch


def shift_window(logits, start, end):
    if start == 0 and end > start:
        return torch.cat((logits[:, :1], logits[:, start:end - 1]), dim=1)
    return logits[:, start - 1:end - 1]


def test_window_shift_discards_previous_window_prediction():
    logits = torch.arange(24).reshape(1, 4, 6)
    result = shift_window(logits, 2, 4)
    assert torch.equal(result[0, 0], logits[0, 1])
    assert torch.equal(result[0, 1], logits[0, 2])


def test_window_shift_uses_same_position_at_block_start():
    logits = torch.arange(24).reshape(1, 4, 6)
    result = shift_window(logits, 0, 4)
    assert torch.equal(result[0, 0], logits[0, 0])
    assert torch.equal(result[0, 1], logits[0, 0])
    assert torch.equal(result[0, 2], logits[0, 1])
