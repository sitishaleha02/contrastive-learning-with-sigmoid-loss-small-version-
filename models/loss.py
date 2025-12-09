# models/loss.py

import torch
import torch.nn as nn
import torch.nn.functional as F


class SigmoidContrastiveLoss(nn.Module):
    def __init__(self, t_init: float = 10.0, b_init: float = -10.0):
        """
        SigLIP-style sigmoid contrastive loss (Algorithm 1).
        t = exp(log_t) is the temperature, b is a learnable bias.
        """
        super().__init__()

        # learnable log-temperature and bias
        self.log_t = nn.Parameter(torch.log(torch.tensor(t_init)))
        self.b = nn.Parameter(torch.tensor(b_init))

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        """
        img: [N, D] image embeddings (L2-normalized)
        txt: [N, D] text embeddings (L2-normalized)
        """
        # cosine similarity matrix [N, N]
        sim = img @ txt.T

        # temperature + bias
        t = self.log_t.exp()
        logits = sim * t + self.b  # [N, N]

        N = logits.size(0)
        device = logits.device

        # labels: +1 on diagonal (positive), -1 off-diagonal (negative)
        labels = -torch.ones_like(logits, device=device)
        idx = torch.arange(N, device=device)
        labels[idx, idx] = 1.0

        # loss = -sum_{i,j} log σ( y_ij * logits_ij ) / N
        loss_per_pair = F.logsigmoid(labels * logits)  # [N, N]
        loss = -loss_per_pair.mean()

        return loss
