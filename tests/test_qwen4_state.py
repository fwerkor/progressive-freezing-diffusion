from v1.qwen4_state import Qwen4StateStack


def test_recurrent_revision_does_not_mutate_committed_state():
    stack = Qwen4StateStack([1, 2])
    stack.layers[1].committed = 'clean'
    stack.begin({1: 'draft', 2: 'draft2'})
    stack.update(1, 'revised')
    assert stack.layers[1].committed == 'clean'
    assert stack.layers[1].tentative == 'revised'


def test_recurrent_commit_merges_only_tentative_state():
    stack = Qwen4StateStack([1])
    stack.layers[1].committed = 'clean'
    stack.begin({1: 'new'})
    stack.commit()
    assert stack.layers[1].committed == 'new'
    assert stack.layers[1].tentative is None
