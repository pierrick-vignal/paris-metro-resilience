"""Recurrent message-passing network ("neural Bellman-Ford") in plain PyTorch."""
from __future__ import annotations

import torch
from torch import nn


class PathGNN(nn.Module):
    """Predicts, for a (source, target) pair, which nodes lie on a shortest path.

    The same message-passing step is applied `steps` times (weights shared),
    so information can travel `steps` hops. The metro graph has diameter 34,
    and experiment.py uses 36 steps.
    Input per node: [is_source, is_target, degree / max_degree] and, in experiment.py, a fourth
    channel `static` = 1 if the node is on a shortest path of the INTACT network (the
    model then only has to learn the correction caused by the disruption).
    """

    def __init__(self, hidden: int = 64, steps: int = 32, in_dim: int = 3):
        super().__init__()
        self.steps = steps
        self.encode = nn.Linear(in_dim, hidden)
        self.message = nn.Linear(2 * hidden, hidden)
        self.update = nn.GRUCell(hidden, hidden)
        self.decode = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, A: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """A: (B, N, N) adjacency, x: (B, N, in_dim) features. Returns logits (B, N)."""
        B, N, _ = x.shape
        deg = A.sum(-1, keepdim=True).clamp(min=1.0)
        An = A / deg  # mean aggregation
        h0 = torch.relu(self.encode(x))
        h = h0
        for _ in range(self.steps):
            m = An @ h  # mean of neighbour states
            m = torch.relu(self.message(torch.cat([h, m], dim=-1)))
            h = self.update(m.reshape(B * N, -1), h.reshape(B * N, -1)).reshape(B, N, -1)
        return self.decode(torch.cat([h, h0], dim=-1)).squeeze(-1)
