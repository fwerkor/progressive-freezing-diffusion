import torch

from v1.prefix_trajectory import collect_prefix_state, prefix_step


class BlockModel:
    def __init__(self, logits):
        self.logits = logits
        self.training = True

    def eval(self):
        self.training = False

    def train(self, value):
        self.training = value

    def __call__(self, **kwargs):
        return type('Output', (), {'logits': self.logits})()


def test_prefix_state_matches_native_shift_and_prompt():
    model = BlockModel(torch.full((1, 4, 10), -20.0))
    model.logits[0, 0, 2] = 20.0
    model.logits[0, 1, 3] = 20.0
    model.logits[0, 2, 4] = 20.0
    model.logits[0, 3, 5] = -1.0
    clean = torch.tensor([[1, 2, 3, 4]])
    noisy, trace = collect_prefix_state(
        model, clean, 9, prompt_length=1)
    assert noisy.tolist() == [[1, 2, 3, 5]]
    assert trace[0]['advance'] == 2
    assert trace[0]['masked'] == 3
    assert trace[0]['correct'] == 2
    assert model.training


def test_low_confidence_tail_remains_masked_without_tentative_reveal():
    model = BlockModel(torch.full((1, 4, 10), -20.0))
    model.logits[0, 0, 2] = 20.0
    model.logits[0, 1, 3] = 20.0
    model.logits[0, 2, 4] = 20.0
    clean = torch.tensor([[1, 2, 3, 4]])
    noisy, trace = collect_prefix_state(
        model, clean, 9, prompt_length=1, tentative_reveal=False)
    assert noisy.tolist() == [[1, 2, 3, 9]]
    assert trace[0]['advance'] == 2


def test_commit_counter_does_not_count_tentative_reveal():
    noisy = torch.full((1, 3), 9)
    logits = torch.full((1, 3, 10), -20.0)
    for position in range(3):
        logits[0, position, position + 1] = 20.0
    updated, advance, _ = prefix_step(noisy, logits, 9)
    assert advance == 3
    assert updated.tolist() == [[1, 2, 3]]
