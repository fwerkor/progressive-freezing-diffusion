"""Learn a pure-diffusion tentative-token remasking head."""

import torch
from torch.nn import functional as F


class RemaskHead(torch.nn.Module):
    """Predict whether a tentative candidate should be re-masked.

    This is a revision control head, not an AR verifier or token acceptor. It
    operates on the diffusion model's hidden state and candidate token only.
    """
    def __init__(self, hidden, vocab):
        super().__init__()
        self.projection = torch.nn.Sequential(
            torch.nn.Linear(hidden + hidden, hidden),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden, 1),
        )
        self.embedding = None

    def forward(self, hidden, candidate, embeddings):
        candidate_embedding = F.embedding(candidate, embeddings).float()
        return self.projection(torch.cat((hidden, candidate_embedding), dim=-1)).squeeze(-1)
