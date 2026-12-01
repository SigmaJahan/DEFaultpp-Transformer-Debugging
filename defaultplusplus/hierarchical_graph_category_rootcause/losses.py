"""Training objective of DEFault++.

    L = L_detect + alpha * L_cat + lambda_rc * L_rc + L_sep
    L_sep = beta * L_ctr + gamma * L_pm

    L_detect  cross-entropy for faulty vs correct over all samples. The two
              classes are balanced by construction, so it is unweighted.
    L_cat     cross-entropy over fault categories on faulty samples, with
              inverse-frequency class weights from the training rows.
    L_rc      per-category cross-entropy over the root causes of the
              ground-truth category, with inverse-frequency class weights
              from the training rows.
    L_ctr     supervised contrastive term on u_i = vec(H_i). For
              each category it averages over the positive pairs of the
              batch, and L_ctr averages over the categories with at least
              one positive pair.
    L_pm      prototype matching against the training-set
              prototypes (mean group embedding per root cause), averaged over the faulty batch samples.

L_rc, L_ctr and L_pm use only faulty samples within their ground-truth
category.
"""
import numpy as np
import torch
import torch.nn.functional as F


def inverse_frequency_weights(labels, n_classes):
    """Inverse-frequency class weights n / (K * n_k) for labels in 0..K-1.

    Classes absent from ``labels`` receive weight 0, which has no effect
    because no target uses them.
    """
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    present = counts > 0
    w = np.zeros(n_classes, dtype=np.float64)
    if present.any():
        w[present] = len(labels) / (present.sum() * counts[present])
    return torch.tensor(w, dtype=torch.float32)


def contrastive_loss_category(u, y_local, temperature=0.1):
    """Supervised contrastive term of one category.

    L^(c) = -1/|P_c| sum_{(i,j) in P_c} log( exp(s_ij / tau)
                                             / sum_{k != i} exp(s_ik / tau) )

    where P_c holds the ordered pairs (i, j), i != j, with the same root
    cause, s is cosine similarity and the denominator runs over the other
    samples of the category in the batch.

    Args:
        u:           (N, G*h) flattened group embeddings of one category.
        y_local:     (N,) local root-cause labels.
        temperature: tau.

    Returns:
        The loss, or None when the category has no positive pair.
    """
    n = u.shape[0]
    if n < 2:
        return None
    same = y_local.unsqueeze(0) == y_local.unsqueeze(1)
    self_mask = torch.eye(n, dtype=torch.bool, device=u.device)
    pos_mask = same & ~self_mask
    if not pos_mask.any():
        return None

    u_norm = F.normalize(u, dim=1)
    sim = (u_norm @ u_norm.t()) / temperature
    sim = sim.masked_fill(self_mask, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -log_prob[pos_mask].mean()


def hierarchical_loss(model, z, h_groups, y_detect, y_category, y_rootcause,
                      category_names, rootcause_local_labels,
                      alpha=1.0, lambda_rc=1.0, beta=0.5, gamma=0.3,
                      temperature=0.1, proto_temperature=0.1,
                      category_weights=None, rootcause_weights=None):
    """Combined DEFault++ loss.

    Args:
        model:                  HierarchicalDiagnosisModel. L_pm uses the
                                prototypes stored on it, which the
                                caller computes from the training data.
        z:                      (N, e) projection z_proj.
        h_groups:               (N, G, h) group embeddings H.
        y_detect:               (N,) 1 for faulty and 0 for correct.
        y_category:             (N,) category index, -1 for correct samples.
        y_rootcause:            (N,) global root-cause index, -1 for correct
                                samples.
        category_names:         category names in index order.
        rootcause_local_labels: category name -> {global index: local index}.
        alpha, lambda_rc:       weights on L_cat and L_rc.
        beta, gamma:            weights on L_ctr and L_pm inside L_sep.
        temperature:            tau of L_ctr.
        proto_temperature:      tau_p of L_pm.
        category_weights:       (C,) inverse-frequency weights for L_cat.
        rootcause_weights:      category name -> (n_rc,) inverse-frequency
                                weights for that category's L_rc term.

    Returns:
        (total loss, dict with "detection", "category", "rootcause",
        "contrastive", "prototype", "separation" and "total").
    """
    device = z.device
    parts = {}

    # L_detect over all samples.
    l_detect = F.cross_entropy(model.detect(z), y_detect)
    parts["detection"] = l_detect.item()
    total = l_detect

    # L_cat over faulty samples.
    faulty = y_detect == 1
    if faulty.any():
        w = category_weights.to(device) if category_weights is not None else None
        l_cat = F.cross_entropy(model.categorize(z[faulty]), y_category[faulty], weight=w)
        parts["category"] = l_cat.item()
        total = total + alpha * l_cat
    else:
        parts["category"] = 0.0

    zero = torch.zeros((), device=device)
    rc_terms, ctr_terms = [], []
    pm_sum, pm_count = zero, 0
    h_flat = h_groups.reshape(h_groups.shape[0], -1)

    for cat_idx, cat_name in enumerate(category_names):
        local_map = rootcause_local_labels.get(cat_name)
        if not local_map:
            continue
        cat_mask = faulty & (y_category == cat_idx)
        if not cat_mask.any():
            continue
        rc_global = y_rootcause[cat_mask].tolist()
        valid = torch.tensor([g in local_map for g in rc_global], dtype=torch.bool, device=device)
        if not valid.any():
            continue
        y_local = torch.tensor([local_map[g] for g in rc_global if g in local_map],
                               dtype=torch.long, device=device)
        z_c = z[cat_mask][valid]
        h_c = h_groups[cat_mask][valid]
        u_c = h_flat[cat_mask][valid]

        # L_rc: class-weighted cross-entropy within the true category.
        rc_logits = model.diagnose(z_c, cat_name)
        if rc_logits is not None:
            w = None
            if rootcause_weights is not None and cat_name in rootcause_weights:
                w = rootcause_weights[cat_name].to(device)
            rc_terms.append(F.cross_entropy(rc_logits, y_local, weight=w))

        # L_ctr: supervised contrastive term for this category.
        if beta > 0:
            l_c = contrastive_loss_category(u_c, y_local, temperature)
            if l_c is not None:
                ctr_terms.append(l_c)

        # L_pm: prototype matching against the training-set prototypes of this category.
        if gamma > 0:
            protos = model._prototypes.get(cat_name)
            if protos is not None:
                d = ((h_c.unsqueeze(1) - protos.unsqueeze(0)) ** 2).sum(dim=(-1, -2))
                logits = -d / proto_temperature
                pm_sum = pm_sum + F.cross_entropy(logits, y_local, reduction="sum")
                pm_count += len(y_local)

    l_rc = torch.stack(rc_terms).mean() if rc_terms else zero
    l_ctr = torch.stack(ctr_terms).mean() if ctr_terms else zero
    l_pm = pm_sum / pm_count if pm_count else zero
    l_sep = beta * l_ctr + gamma * l_pm

    parts["rootcause"] = l_rc.item()
    parts["contrastive"] = l_ctr.item()
    parts["prototype"] = l_pm.item()
    parts["separation"] = l_sep.item()

    total = total + lambda_rc * l_rc + l_sep
    parts["total"] = total.item()
    return total, parts
