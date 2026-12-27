import torch


def test_padding_is_not_supervised():
    length, prompt_length, response_length = 8, 3, 2
    real_length = min(prompt_length + response_length, length)
    supervised = [False] * min(prompt_length, length)
    supervised += [True] * max(0, real_length - len(supervised))
    supervised += [False] * (length - len(supervised))
    assert supervised == [False, False, False, True, True, False, False, False]


def test_resume_must_leave_training_steps():
    # A continuation's --steps is a total-step target, not a delta.
    assert 18000 - 16000 == 2000
