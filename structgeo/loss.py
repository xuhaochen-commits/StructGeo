"""Image-level retrieval losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedInfoNCE(nn.Module):
    """
    Soft-target InfoNCE that down-weights the positive based on per-pair
    overlap weights (e.g. drone<->satellite IoU). Ported from Game4Loc
    (GTA-UAV-main/Game4Loc/game4loc/loss.py).

    eps_i = 1 - 1 / (1 + exp(-k * w_i))     # higher overlap -> lower eps -> harder target
    L_i  = (1 - eps_i) * (-s_ii + logsumexp(s_i,:))
         + eps_i       * (-mean(s_i,:) + logsumexp(s_i,:))

    Compared to Game4Loc's reference impl, the per-batch python loop is
    replaced with a vectorized form (mathematically identical).
    """

    def __init__(self, label_smoothing=0.1, k=5,
                 device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        self.k = float(k)
        self.device = device

    def _row_loss(self, similarity_matrix, eps):
        diag = torch.diagonal(similarity_matrix)
        lse = torch.logsumexp(similarity_matrix, dim=1)
        row_mean = similarity_matrix.mean(dim=1)
        loss_per = (1.0 - eps) * (-diag + lse) + eps * (-row_mean + lse)
        return loss_per.mean()

    def forward(self, image_features1, image_features2, logit_scale,
                positive_weights=None):
        image_features1 = F.normalize(image_features1, dim=-1)
        image_features2 = F.normalize(image_features2, dim=-1)

        logits_per_image1 = logit_scale * image_features1 @ image_features2.T
        logits_per_image2 = logits_per_image1.T

        B = logits_per_image1.shape[0]
        device = logits_per_image1.device
        dtype = logits_per_image1.dtype

        if positive_weights is not None:
            w = positive_weights.to(device=device, dtype=dtype).view(-1)
            eps = 1.0 - 1.0 / (1.0 + torch.exp(-self.k * w))
        else:
            eps = torch.full((B,), self.label_smoothing, device=device, dtype=dtype)

        loss1 = self._row_loss(logits_per_image1, eps)
        loss2 = self._row_loss(logits_per_image2, eps)
        return (loss1 + loss2) / 2.0
