import torch

from v1.planner import WindowPlanner


def test_window_planner_produces_joint_window_condition():
    planner = WindowPlanner(32, width=8, plan_dim=16)
    output = planner(torch.randn(2, 5, 32))
    assert output.shape == (2, 8, 32)
    assert not torch.allclose(output[:, 0], output[:, 1])


def test_window_planner_backpropagates():
    planner = WindowPlanner(32, width=8, plan_dim=16)
    output = planner(torch.randn(2, 5, 32))
    output.square().mean().backward()
    assert planner.query.grad is not None
