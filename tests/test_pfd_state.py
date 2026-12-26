from v1.state import PFDState


def test_revision_does_not_change_committed_prefix():
    state = PFDState(committed=[1, 2], tentative=[3, 4])
    state.revise(1, 9)
    assert state.clean_prefix() == (1, 2)
    assert state.visible() == (1, 2, 3, 9)


def test_commit_is_monotone_and_preserves_order():
    state = PFDState(tentative=[3, 4, 5])
    assert state.commit(2) == (3, 4)
    assert state.clean_prefix() == (3, 4)
    state.revise(0, 8)
    assert state.clean_prefix() == (3, 4)
    assert state.visible() == (3, 4, 8)
