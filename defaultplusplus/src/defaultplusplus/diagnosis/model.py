"""DEFault++ hierarchical diagnostic model.

  Level 1  Fault detection:      a two-layer MLP on z_proj (faulty or correct).
  Level 2  Fault categorization: a two-layer MLP on z_proj (C categories).
  Level 3  Root-cause diagnosis: the prototypical classifier on the group
                                 embedding matrix H. Each root cause is
                                 represented by the mean group embedding of
                                 its training samples, and an
                                 instance is assigned to the nearest
                                 prototype within the predicted category.
                                 The squared distance decomposes
                                 over feature groups, which gives the
                                 per-group explanation scores.

The shared encoder is the feature-group encoders, FPG message
passing and the projection W_proj. The per-category
root-cause heads on z_proj are trained with L_rc and are not used to
produce the Level 3 prediction.
"""
import torch
import torch.nn as nn

from ._group_encoder import GraphAggregator, GroupEncoder


class HierarchicalDiagnosisModel(nn.Module):
    """Shared encoder, Level 1 and Level 2 heads, root-cause heads and
    the prototype store used by the Level 3 prototypical classifier.

    ``encode`` returns
      z:        (batch, embedding_dim) projection z_proj for Levels 1 and 2
      h_groups: (batch, n_groups, hidden_dim) group embeddings H for Level 3
    """

    def __init__(self, group_dims=None, adjacency=None,
                 hidden_dim=32, embedding_dim=64, n_message_passing=3,
                 dropout=0.1, n_categories=0,
                 category_sizes=None, group_names=None):
        """
        Args:
            group_dims:        mapping from group name to its feature count.
            adjacency:         (G, G) group-level FPG adjacency, or None to
                               build the model without message passing
                               (the -FPG and -FPG-Sep variants).
            hidden_dim:        group embedding dimension h.
            embedding_dim:     projection dimension e.
            n_message_passing: number of message-passing rounds.
            dropout:           dropout inside the group encoders and heads.
            n_categories:      number of fault categories C.
            category_sizes:    mapping from category name to its number of
                               root causes.
            group_names:       feature-group names, sorted internally.
        """
        super().__init__()
        if not group_dims:
            raise ValueError("group_dims is required")
        self.hidden_dim = hidden_dim
        self.embedding_dim = embedding_dim
        self.n_categories = n_categories
        self.category_sizes = category_sizes or {}

        self._group_names = sorted(group_names) if group_names else sorted(group_dims)
        self.n_groups = len(self._group_names)

        # Shared encoder made of group encoders, message passing and the projection.
        self.group_encoder = GroupEncoder(group_dims, hidden_dim=hidden_dim,
                                          dropout=dropout)
        self.projection = nn.Linear(hidden_dim * self.n_groups, embedding_dim)
        if adjacency is not None:
            self.aggregator = GraphAggregator(
                hidden_dim, adjacency, n_rounds=n_message_passing, dropout=0.0)
        else:
            self.aggregator = None

        # Level 1: fault detection head.
        self.detection_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, 2),
        )

        # Level 2: fault categorization head.
        self.category_head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim // 2, n_categories),
        )

        # Per-category root-cause heads, trained with L_rc.
        self.rootcause_heads = nn.ModuleDict()
        for cat_name, n_rc in self.category_sizes.items():
            if n_rc >= 2:
                self.rootcause_heads[cat_name] = nn.Sequential(
                    nn.Linear(embedding_dim, embedding_dim // 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(embedding_dim // 2, n_rc),
                )

        # Root-cause prototypes per category, shape (n_rc, n_groups, hidden_dim).
        # They are computed from training data with compute_prototypes.
        self._prototypes = {}

    @property
    def group_names(self):
        return self._group_names

    def encode(self, x, group_indices=None):
        """Shared encoder: features -> (z_proj, H)."""
        encoded = self.group_encoder.forward_flat(x, group_indices)
        h_list = []
        for name in self.group_encoder.group_names:
            if name in encoded:
                h_list.append(encoded[name])
            else:
                h_list.append(torch.zeros(x.shape[0], self.hidden_dim,
                                          device=x.device))
        h_stack = torch.stack(h_list, dim=1)

        if self.aggregator is not None:
            h_stack = self.aggregator(h_stack)

        z = self.projection(h_stack.reshape(x.shape[0], -1))
        return z, h_stack

    def detect(self, z):
        """Level 1: (batch, embedding_dim) -> (batch, 2) logits."""
        return self.detection_head(z)

    def categorize(self, z):
        """Level 2: (batch, embedding_dim) -> (batch, n_categories) logits."""
        return self.category_head(z)

    def diagnose(self, z, category_name):
        """Root-cause head of one category: (batch, embedding_dim) -> (batch, n_rc) logits."""
        if category_name in self.rootcause_heads:
            return self.rootcause_heads[category_name](z)
        return None

    # -- Level 3: prototypical classifier -------------------------------------

    def compute_prototypes(self, h_groups, y_local, category_name):
        """Store the mean group embedding of each root cause.

        Args:
            h_groups:      (N, n_groups, hidden_dim) training embeddings of
                           one category.
            y_local:       (N,) local root-cause labels in 0..n_rc-1.
            category_name: the category these samples belong to.
        """
        n_rc = self.category_sizes.get(category_name, 0)
        if n_rc < 2:
            return
        protos = torch.zeros(n_rc, self.n_groups, self.hidden_dim,
                             device=h_groups.device)
        for c in range(n_rc):
            mask = y_local == c
            if mask.sum() > 0:
                protos[c] = h_groups[mask].mean(dim=0)
        self._prototypes[category_name] = protos.detach()

    def diagnose_proto(self, h_groups, category_name):
        """Nearest-prototype root-cause prediction within one category.

        Args:
            h_groups:      (batch, n_groups, hidden_dim).
            category_name: the category whose prototypes are compared.

        Returns:
            preds:       (batch,) local index of the nearest prototype.
            distances:   (batch, n_rc) squared distance d(H, pi).
            group_dists: (batch, n_rc, n_groups) per-group terms d_g.
        """
        if category_name not in self._prototypes:
            return None, None, None
        protos = self._prototypes[category_name]
        diff = h_groups.unsqueeze(1) - protos.unsqueeze(0)
        group_dists = (diff ** 2).sum(dim=-1)
        distances = group_dists.sum(dim=-1)
        preds = distances.argmin(dim=-1)
        return preds, distances, group_dists

    def explain_diagnosis(self, h_groups, category_name, pred_rc_idx=None):
        """Feature-group importance scores for a root-cause prediction.

        For each sample, the predicted prototype r_hat is compared with the
        nearest alternative r_tilde in the same category. The per-group
        contribution is Delta_g = d_g(r_tilde) - d_g(r_hat), and
        the importance score is w_g = max(Delta_g, 0) / sum of the positive
        Delta values.

        Args:
            h_groups:      (batch, G, h) group embeddings.
            category_name: the predicted fault category c_hat.
            pred_rc_idx:   optional (batch,) predicted local root-cause
                           indices. The nearest prototype is used when it
                           is omitted.

        Returns:
            A list with one dict per sample, mapping group name to w_g, or
            None when no prototypes are stored for ``category_name``.
        """
        preds, distances, group_dists = self.diagnose_proto(h_groups, category_name)
        if preds is None:
            return None
        if pred_rc_idx is not None:
            preds = pred_rc_idx

        n_rc = group_dists.shape[1]
        explanations = []
        for i in range(h_groups.shape[0]):
            if n_rc < 2:
                explanations.append({name: 1.0 / self.n_groups for name in self._group_names})
                continue
            rc_pred = int(preds[i].item())
            rivals = distances[i].clone()
            rivals[rc_pred] = float("inf")
            rc_alt = int(rivals.argmin().item())

            delta_g = group_dists[i, rc_alt] - group_dists[i, rc_pred]
            pos = torch.clamp(delta_g, min=0.0)
            denom = pos.sum().item()
            if denom < 1e-10:
                # No group favors the prediction, so the scores are uniform.
                expl = {name: 1.0 / self.n_groups for name in self._group_names}
            else:
                expl = {name: float(pos[j].item() / denom)
                        for j, name in enumerate(self._group_names)}
            explanations.append(expl)
        return explanations
