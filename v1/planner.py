"""A block-level joint planner for pure diffusion windows."""

import torch
from torch import nn


class WindowPlanner(nn.Module):
    """Predict all window positions jointly from clean-prefix hidden states."""

    def __init__(self, hidden_size, width=32, plan_dim=128):
        super().__init__()
        self.width = width
        self.plan_dim = plan_dim
        self.query = nn.Parameter(torch.randn(width, plan_dim) * 0.02)
        self.prefix = nn.Linear(hidden_size, plan_dim)
        self.cross = nn.MultiheadAttention(plan_dim, 4, batch_first=True)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                plan_dim, nhead=4, dim_feedforward=plan_dim * 4,
                batch_first=True, activation='gelu'),
            num_layers=2)
        self.output = nn.Linear(plan_dim, hidden_size)

    def forward(self, prefix_hidden):
        summary = self.prefix(prefix_hidden)
        plan = self.query.unsqueeze(0).expand(prefix_hidden.shape[0], -1, -1)
        plan, _ = self.cross(plan, summary, summary)
        plan = self.blocks(plan)
        return self.output(plan)
