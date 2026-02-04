"""Factorization Machine layer"""

import torch
import torch.nn as nn


class FMLayer(nn.Module):
    """Factorization Machine for pairwise feature interactions"""

    def __init__(self):
        super().__init__()

    def forward(self, embeddings):
        """
        Compute FM component: Σ Σ <v_i, v_j> x_i x_j # complexity O(n²k)

        Efficient implementation: (Σx_i·v_i)² - Σ(x_i·v_i)² # complexity O(nk)

        Args:
            embeddings: list of tensors [(batch_size, embedding_dim), ...]

        Returns:
            fm_output: (batch_size, 1)
        """
        stacked_embeddings = torch.stack(embeddings, dim=1)

        square_of_sum = torch.sum(stacked_embeddings, dim=1) ** 2

        sum_of_square = torch.sum(stacked_embeddings ** 2, dim=1)

        fm_output = 0.5 * torch.sum(square_of_sum - sum_of_square, dim=1, keepdim=True)

        return fm_output # (batch_size, 1) Single scalar value per sample that represents the sum of all pairwise feature interactions.
