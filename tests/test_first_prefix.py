import torch

from v1.train_first_prefix import extra_prefix


def fixture(native_ready):
    return dict(
        native_reveal=torch.tensor(native_ready),
        # The first native forward starts from an entirely masked window.
        first_masked=torch.ones(4, dtype=torch.bool),
    )


def confident_logits(confidences):
    logits = torch.full((1, 4, 16), -10.0)
    for position, confidence in enumerate(confidences):
        # Sixteen-class softmax with fifteen equal alternatives at -10:
        # x = log(p / ((1-p) / (15*exp(-10)))).
        logit = (torch.logit(torch.tensor(confidence)) +
                 torch.log(torch.tensor(15.0)) - 10.0).item()
        logits[0, position, position + 1] = logit
    return logits


def test_native_high_confidence_reveal_extends_extra_prefix():
    extra, _, _ = extra_prefix(
        fixture([True, False, False, False]),
        confident_logits([.9, .9, .9, .1]), 15)
    assert extra.tolist() == [[False, True, True, False]]


def test_medium_confidence_native_reveal_still_extends_prefix():
    extra, _, _ = extra_prefix(
        fixture([True, False, False, False]),
        confident_logits([.6, .9, .9, .1]), 15)
    # Production PFD uses confidence, not whether native's reveal was forced.
    assert extra.tolist() == [[False, True, True, False]]


def test_forced_low_confidence_reveal_stops_extra_prefix():
    extra, _, _ = extra_prefix(
        fixture([False, False, False, False]),
        confident_logits([.1, .9, .9, .1]), 15)
    assert extra.tolist() == [[False, False, False, False]]


def test_extra_prefix_stops_at_low_confidence_position():
    extra, _, _ = extra_prefix(
        fixture([True, False, False, False]),
        confident_logits([.9, .9, .9, .1]), 15)
    assert extra.tolist() == [[False, True, True, False]]
