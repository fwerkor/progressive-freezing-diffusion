import torch

from v1.train_batch_joint import make_window


def test_window_requires_supervised_target_span():
    row = dict(ids=list(range(7)), supervised=[True] * 7)
    assert make_window(row, 32, 8, 64, 151665, 'cpu') is None
    row = dict(ids=list(range(16)), supervised=[False] * 8 + [True] * 8)
    assert make_window(row, 32, 8, 64, 151665, 'cpu') is None
    row = dict(ids=list(range(40)), supervised=[True] * 16 + [False] * 24)
    row['supervised'] = [True] * 40
    noisy, start, first, last = make_window(row, 32, 8, 64, 151665, 'cpu')
    assert start == 0 and first == 1 and last == 8
    assert noisy.tolist() == [[0] + [151665] * 31]
    assert (noisy[:, 1:] == 151665).all()
