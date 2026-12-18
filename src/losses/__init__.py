"""Multiclass focal and effective-sample losses."""
import numpy as np
import torch
from torch.nn.functional import log_softmax


def effective_weights(y, beta):
    """Return mean-one class weights estimated exclusively on fit rows."""
    counts = np.bincount(y, minlength=3)
    if not 0 <= beta < 1 or np.any(counts == 0):
        raise ValueError("Effective weights require beta in [0,1) and three observed classes")
    weights = (1 - beta) / (1 - beta ** counts)
    return weights / weights.mean()


def focal_loss(logits, targets, gamma=0.0, weights=None):
    """Use plain softmax confidence in the focal term, independently of weights."""
    log_p = log_softmax(logits.float(), dim=1).gather(1, targets[:, None]).squeeze(1)
    alpha = torch.ones_like(log_p) if weights is None else weights[targets]
    return (-alpha * (1 - log_p.exp()).pow(gamma) * log_p).sum() / alpha.sum()

