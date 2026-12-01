"""Feature-group encoding and FPG message passing.

GroupEncoder    One MLP per feature group. Each group z_g is
                encoded to h_g in R^h, and the group embeddings form the
                matrix H in R^{G x h}.
GraphAggregator FPG message passing on H. Each round applies
                    H' = ReLU(A_hat H W_msg)
                with the row-normalized group-level adjacency A_hat
                (self-loops included) and a separate learnable
                W_msg in R^{h x h} per round. The number of rounds is
                three by default and is selected by grid search over
                {1, ..., 5} on the inner validation fold.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupEncoder(nn.Module):
    """Encodes each feature group with its own two-layer MLP."""

    def __init__(self, group_dims: dict[str, int], hidden_dim: int = 32, dropout: float = 0.1):
        """
        Args:
            group_dims: mapping from group name to the number of features
                        in that group.
            hidden_dim: output dimension h of every group encoder.
            dropout:    dropout rate between the two layers.
        """
        super().__init__()
        self.group_names = sorted(group_dims.keys())
        self.hidden_dim = hidden_dim
        self.n_groups = len(self.group_names)

        self.encoders = nn.ModuleDict()
        for name in self.group_names:
            in_dim = group_dims[name]
            self.encoders[name] = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )

    def forward(self, x_groups: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Encode each group independently.

        Args:
            x_groups: mapping from group name to a (batch, group_features)
                      tensor.

        Returns:
            Mapping from group name to its (batch, hidden_dim) embedding.
        """
        encoded = {}
        for name in self.group_names:
            if name in x_groups:
                encoded[name] = self.encoders[name](x_groups[name])
        return encoded

    def forward_flat(self, x: torch.Tensor, group_indices: dict[str, list[int]]) -> dict[str, torch.Tensor]:
        """Split a flat feature vector by group and encode each part.

        Args:
            x:             (batch, total_features) tensor.
            group_indices: mapping from group name to its column indices.
        """
        x_groups = {}
        for name in self.group_names:
            if name in group_indices:
                x_groups[name] = x[:, group_indices[name]]
        return self.forward(x_groups)


class GraphAggregator(nn.Module):
    """FPG message passing on the stacked group embeddings.

    Each round applies H' = ReLU(A_hat H W_msg). A_hat is the adjacency
    with self-loops added and each row divided by its sum, and it is
    stored as a fixed buffer. Each round has its own W_msg.
    """

    def __init__(self, hidden_dim: int, adjacency: np.ndarray, n_rounds: int = 3,
                 dropout: float = 0.0):
        """
        Args:
            hidden_dim: group embedding dimension h.
            adjacency:  (G, G) group-level adjacency. The default FPG is
                        binary. Weighted matrices are accepted for the
                        edge-weighting variants.
            n_rounds:   number of message-passing rounds.
            dropout:    dropout applied after each round. The message-passing
                        update has none, so the default is 0.
        """
        super().__init__()
        self.n_rounds = n_rounds

        adj = np.array(adjacency, dtype=np.float32)
        np.fill_diagonal(adj, np.maximum(np.diag(adj), 1.0))
        row_sum = adj.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        self.register_buffer("adj", torch.from_numpy(adj / row_sum))

        self.W_msg = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim, bias=False)
            for _ in range(n_rounds)
        ])
        self.dropout = nn.Dropout(dropout)

    def forward(self, group_reprs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            group_reprs: H with shape (batch, G, h).
        Returns:
            H after ``n_rounds`` rounds of message passing, shape (batch, G, h).
        """
        h = group_reprs
        for t in range(self.n_rounds):
            messages = torch.einsum("gj,bjd->bgd", self.adj, h)
            h = self.dropout(F.relu(self.W_msg[t](messages)))
        return h
