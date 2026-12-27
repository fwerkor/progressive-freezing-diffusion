import torch

from v1.train_batch_joint import make_window


def test_window_requires_supervised_target_span():
    row = dict(ids=list(range(7)), supervised=[True] * 7)
    assert make_window(row, 32, 8, 64, 151665, 'cpu') is None

    row = dict(ids=list(range(16)), supervised=[True] * 7 + [False] + [True] * 8)
    assert make_window(row, 32, 8, 64, 151665, 'cpu') is None

    row = dict(ids=list(range(40)), supervised=[False] * 8 + [True] * 8 + [False] * 24)
    noisy, start, first, last = make_window(row, 32, 8, 64, 151665, 'cpu')
    assert start == 0 and first == 9 and last == 16
    assert noisy[0, :9].tolist() == list(range(9))
    assert (noisy[:, 9:] == 151665).all()


def test_window_rejects_unaligned_ids_and_supervision():
    row = dict(ids=list(range(16)), supervised=[True] * 8)
    try:
        make_window(row, 32, 8, 64, 151665, 'cpu')
    except ValueError as error:
        assert 'aligned' in str(error)
    else:
        raise AssertionError('unaligned supervision must be rejected')
