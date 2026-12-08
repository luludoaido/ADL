import torch.nn as nn
import torch
import numpy as np

class CatEmbeddings(nn.Module):
    """Embeds all categorical features with one shared lookup table.

    Each feature gets its own block of rows in the table. Codes are shifted by
    a per-feature offset, so equal codes in different features map to
    different embedding vectors.

    Args:
        cardinalities (list[int]): Number of distinct codes of each
            categorical feature (including code 0 for missing/unseen). Usually
            `TabPreprocessor.cardinalities`.
        dim (int): Size of each embedding vector.

    Attributes:
        offsets (torch.Tensor): Long tensor of shape (n_cat,) with the first
            table row of each feature. Registered as a buffer (not trained).
        emb (nn.Embedding): Table with `sum(cardinalities)` rows and `dim`
            columns.

    Example:
        >>> emb = CatEmbeddings([3, 2, 4], dim=8)
        >>> emb(torch.tensor([[2, 1, 3]])).shape
        torch.Size([1, 3, 8])
    """

    def __init__(self, cardinalities, dim):
        super().__init__()
        offsets = torch.tensor([0] + list(np.cumsum(cardinalities)[:-1]), dtype=torch.long)
        self.register_buffer("offsets", offsets)
        self.emb = nn.Embedding(int(sum(cardinalities)), dim)

    def forward(self, x_cat):
        """Looks up the embedding of every categorical value.

        Args:
            x_cat (torch.Tensor): Long tensor of shape (B, n_cat) with integer
                codes, where column i is in [0, cardinalities[i]).

        Returns:
            torch.Tensor: Float tensor of shape (B, n_cat, dim).
        """
        return self.emb(x_cat + self.offsets)