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


def fixture():
    # With nine alternatives, logit gaps 5 and 0.1 give probabilities
    # approximately 0.947 and 0.334, respectively.
    logits = torch.zeros((1, 4, 10))
    logits[0, 0, 2] = 5.0
    logits[0, 1, 3] = 5.0
    logits[0, 2, 4] = 0.1
    return BlockModel(logits), torch.tensor([[1, 2, 3, 4]])


def test_prefix_state_matches_native_shift_and_prompt():
    model, clean = fixture()
    noisy, trace = collect_prefix_state(model, clean, 9, prompt_length=1)
    assert noisy.tolist() == [[1, 2, 3, 4]]
    assert trace[0]['advance'] == 2
    assert trace[0]['masked'] == 3
    assert trace[0]['correct'] == 3
    assert model.training


def test_low_confidence_tail_remains_masked_without_tentative_reveal():
    model, clean = fixture()
    noisy, trace = collect_prefix_state(
        model, clean, 9, prompt_length=1, tentative_reveal=False)
    assert noisy.tolist() == [[1, 2, 3, 9]]
    assert trace[0]['advance'] == 2
    assert trace[0]['correct'] == 2


def test_commit_counter_does_not_count_tentative_reveal():
    noisy = torch.full((1, 3), 9)
    logits = torch.zeros((1, 3, 10))
    for position in range(3):
        logits[0, position, position + 1] = 5.0
    updated, advance, _ = prefix_step(noisy, logits, 9)
    assert advance == 3
    assert updated.tolist() == [[1, 2, 3]]
