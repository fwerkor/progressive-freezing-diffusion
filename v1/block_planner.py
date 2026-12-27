"""A bidirectional block planner for parallel masked-token prediction."""

import torch


class BlockPlanner(torch.nn.Module):
    def __init__(self, hidden, vocab, block=8, layers=2, heads=8):
        super().__init__()
        self.position = torch.nn.Embedding(block, hidden)
        encoder = torch.nn.TransformerEncoderLayer(
            hidden, heads, hidden * 4, dropout=0.0,
            batch_first=True, norm_first=True, activation='gelu')
        self.encoder = torch.nn.TransformerEncoder(encoder, layers)
        self.output = torch.nn.Linear(hidden, vocab, bias=False)

    def forward(self, hidden, labels=None):
        hidden = self.encoder(hidden + self.position.weight[None])
        logits = self.output(hidden)
        if labels is None:
            return logits
        loss = torch.nn.functional.cross_entropy(
            logits.float().flatten(0, 1), labels.flatten(), ignore_index=-100)
        return loss, logits
