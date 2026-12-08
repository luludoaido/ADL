import torch.nn as nn
import torch
import math
from utils.embedding import CatEmbeddings
import torch.nn.functional as F

class MLPEncoder(nn.Module):
    """Feed-forward tabular encoder (baseline).

    Categorical codes are embedded and flattened, concatenated with the
    numeric features, and passed through `n_layers` blocks of
    Linear -> BatchNorm -> ReLU -> Dropout, followed by a final linear layer.

    Args:
        n_num (int): Number of numeric features (`TabPreprocessor.n_num`).
        cardinalities (list[int]): Number of codes per categorical feature
            (`TabPreprocessor.cardinalities`).
        cat_dim (int): Embedding size of each categorical feature. Defaults to 8.
        hidden (int): Width of the hidden layers. Defaults to 256.
        n_layers (int): Number of hidden blocks. Defaults to 2.
        out_dim (int): Size of the output embedding. Defaults to 128.
        dropout (float): Dropout probability. Defaults to 0.1.

    Note:
        BatchNorm needs more than one sample per batch in training mode.
    """

    def __init__(self, n_num, cardinalities, cat_dim=8, hidden=256,
                 n_layers=2, out_dim=128, dropout=0.1):
        super().__init__()
        self.cat_emb = CatEmbeddings(cardinalities, cat_dim)
        d = n_num + len(cardinalities) * cat_dim
        layers = []
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.BatchNorm1d(hidden),
                       nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x_num, x_cat):
        """Encodes a batch of patients.

        Args:
            x_num (torch.Tensor): Float tensor of shape (B, n_num).
            x_cat (torch.Tensor): Long tensor of shape (B, n_cat).

        Returns:
            torch.Tensor: Float tensor of shape (B, out_dim).
        """
        return self.net(torch.cat([x_num, self.cat_emb(x_cat).flatten(1)], dim=1))


class FTTransformer(nn.Module):
    """Feature Tokenizer + Transformer (Gorishniy et al., 2021).

    Every feature becomes a `d_token`-dimensional token: numeric feature i is
    `x_i * w_i + b_i` (learned per feature), categorical features use an
    embedding plus a learned bias. A learnable `[CLS]` token is prepended, the
    sequence goes through a pre-norm Transformer encoder, and the output at
    the `[CLS]` position is projected to the embedding. Self-attention lets the
    model learn interactions between features.

    Args:
        n_num (int): Number of numeric features.
        cardinalities (list[int): Number of codes per categorical feature.
        d_token (int): Token size. Must be divisible by `n_heads`. Defaults to 64.
        n_layers (int): Number of Transformer layers. Defaults to 3.
        n_heads (int): Number of attention heads. Defaults to 8.
        dropout (float): Dropout probability. Defaults to 0.1.
        out_dim (int): Size of the output embedding. Defaults to 128.
    """

    def __init__(self, n_num, cardinalities, d_token=64, n_layers=3,
                 n_heads=8, dropout=0.1, out_dim=128):
        super().__init__()
        self.num_w = nn.Parameter(torch.empty(n_num, d_token))
        self.num_b = nn.Parameter(torch.empty(n_num, d_token))
        bound = 1 / math.sqrt(d_token)
        nn.init.uniform_(self.num_w, -bound, bound)
        nn.init.uniform_(self.num_b, -bound, bound)
        self.cat_emb = CatEmbeddings(cardinalities, d_token)
        self.cat_b = nn.Parameter(torch.zeros(len(cardinalities), d_token))
        self.cls = nn.Parameter(torch.empty(1, 1, d_token))
        nn.init.uniform_(self.cls, -bound, bound)
        layer = nn.TransformerEncoderLayer(
            d_model=d_token, nhead=n_heads, dim_feedforward=d_token * 2,
            dropout=dropout, activation="relu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d_token), nn.ReLU(),
                                  nn.Linear(d_token, out_dim))

    def forward(self, x_num, x_cat):
        """Encodes a batch of patients.

        Args:
            x_num (torch.Tensor): Float tensor of shape (B, n_num).
            x_cat (torch.Tensor): Long tensor of shape (B, n_cat).

        Returns:
            torch.Tensor: Float tensor of shape (B, out_dim), taken from the
            `[CLS]` token.
        """
        tok_num = x_num.unsqueeze(-1) * self.num_w + self.num_b   # (B, n_num, d)
        tok_cat = self.cat_emb(x_cat) + self.cat_b                # (B, n_cat, d)
        cls = self.cls.expand(x_num.size(0), -1, -1)              # (B, 1, d)
        h = self.encoder(torch.cat([cls, tok_num, tok_cat], dim=1))[:, 0]
        embedding = self.head(h)
        return F.normalize(embedding, dim=-1)


class TabMEncoder(nn.Module): # drop it?
    """TabM-mini tabular encoder (Gorishniy et al., 2024).

    Simulates an ensemble of `k` MLPs in a single forward pass. All members
    share the same weights, except that each multiplies the input by its own
    learned vector (initialized to random +1/-1). The `k` output embeddings are
    averaged (or returned separately).

    Args:
        n_num (int): Number of numeric features.
        cardinalities (list[int]): Number of codes per categorical feature.
        k (int): Number of ensemble members. Defaults to 16.
        cat_dim (int): Embedding size of each categorical feature. Defaults to 8.
        hidden (int): Width of the hidden layers. Defaults to 256.
        n_layers (int): Number of hidden layers. Defaults to 2.
        out_dim (int): Size of the output embedding. Defaults to 128.
        dropout (float): Dropout probability. Defaults to 0.1.
    """

    def __init__(self, n_num, cardinalities, k=16, cat_dim=8, hidden=256,
                 n_layers=2, out_dim=128, dropout=0.1):
        super().__init__()
        self.cat_emb = CatEmbeddings(cardinalities, cat_dim)
        d_in = n_num + len(cardinalities) * cat_dim
        self.r = nn.Parameter(torch.randint(0, 2, (k, d_in)).float() * 2 - 1)
        layers, d = [], d_in
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(d, out_dim)

    def forward(self, x_num, x_cat, return_all=False):
        """Encodes a batch of patients.

        Args:
            x_num (torch.Tensor): Float tensor of shape (B, n_num).
            x_cat (torch.Tensor): Long tensor of shape (B, n_cat).
            return_all (bool): If True, return the embedding of every ensemble
                member instead of their mean. Defaults to False.

        Returns:
            torch.Tensor: Shape (B, out_dim), or (B, k, out_dim) if
            `return_all` is True.
        """
        x = torch.cat([x_num, self.cat_emb(x_cat).flatten(1)], dim=1)   # (B, d)
        z = self.head(self.backbone(x.unsqueeze(1) * self.r))           # (B, k, out)
        return z if return_all else z.mean(dim=1)
    

class StrokeMedBERT(nn.Module):
    """Stroke-specific MedBERT-style encoder for tabular patient data.

    The model is compatible with the same inputs as every encoder in this
    module:

    * ``x_num``: float tensor with shape ``(batch, n_num)``
    * ``x_cat``: long tensor with shape ``(batch, n_cat)``

    The constructor accepts ``n_num`` and ``cardinalities`` directly, matching
    ``TabPreprocessor.n_num`` and ``TabPreprocessor.cardinalities``.

    Optional masked-feature training is available through ``mask_positions``.
    With ``return_details=True``, the method also returns reconstructed numeric
    values and categorical logits.

    Args:
        n_num: Number of numeric columns.
        cardinalities: Number of codes for each categorical column.
        numeric_domains: Optional clinical-domain id for each numeric column.
        categorical_domains: Optional clinical-domain id for each categorical column.
        num_domains: Number of entries in the domain embedding table.
        d_model: Transformer token size. Must be divisible by ``n_heads``.
        n_heads: Number of transformer heads.
        n_layers: Number of transformer layers.
        out_dim: Output embedding size. Defaults to 128 for this project.
        dropout: Transformer and projection dropout.
    """

    def __init__(
        self,
        n_num=None,
        cardinalities=None,
        numeric_domains=None,
        categorical_domains=None,
        num_domains=None,
        d_model=128,
        n_heads=4,
        n_layers=4,
        out_dim=128,
        dropout=0.1,
        embedding_dim=None,
        num_numeric=None,
        cat_cardinalities=None,
        **kwargs,
    ):
        super().__init__()

        # Backward-compatible keyword names for the original API.
        if n_num is None:
            n_num = num_numeric
        if cardinalities is None:
            cardinalities = cat_cardinalities
        if n_num is None or cardinalities is None:
            raise TypeError(
                "StrokeMedBERT requires n_num and cardinalities "
                "(or num_numeric and cat_cardinalities)"
            )

        # Permit extra spelling variants without breaking callers.
        if "n_num" in kwargs:
            n_num = kwargs.pop("n_num")
        if "cardinalities" in kwargs:
            cardinalities = kwargs.pop("cardinalities")
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected arguments: {unknown}")

        cardinalities = list(cardinalities)
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        # ``embedding_dim`` was used by an earlier draft.  Keep it as an alias.
        if embedding_dim is not None:
            out_dim = embedding_dim

        self.n_num = int(n_num)
        self.cardinalities = cardinalities
        self.num_numeric = int(n_num)
        self.num_categorical = len(cardinalities)
        self.num_features = self.num_numeric + self.num_categorical

        bound = 1 / math.sqrt(d_model)

        # Numerical features use the same feature-wise linear tokenizer as
        # FTTransformer, rather than one shared linear layer for all values.
        self.num_weight = nn.Parameter(
            torch.empty(self.num_numeric, d_model)
        )
        self.num_bias = nn.Parameter(
            torch.zeros(self.num_numeric, d_model)
        )
        nn.init.uniform_(self.num_weight, -bound, bound)

        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(cardinality, d_model)
            for cardinality in cardinalities
        ])

        self.feature_embedding = nn.Embedding(
            self.num_features, d_model
        )

        if numeric_domains is None:
            numeric_domains = [0] * self.num_numeric
        if categorical_domains is None:
            categorical_domains = [1] * self.num_categorical

        if len(numeric_domains) != self.num_numeric:
            raise ValueError("numeric_domains must contain one id per numeric feature")
        if len(categorical_domains) != self.num_categorical:
            raise ValueError(
                "categorical_domains must contain one id per categorical feature"
            )

        if num_domains is None:
            num_domains = max(
                int(max(numeric_domains, default=-1)),
                int(max(categorical_domains, default=-1)),
            ) + 1

        self.domain_embedding = nn.Embedding(num_domains, d_model)

        self.register_buffer(
            "numeric_domains",
            torch.tensor(numeric_domains, dtype=torch.long),
        )
        self.register_buffer(
            "categorical_domains",
            torch.tensor(categorical_domains, dtype=torch.long),
        )

        self.cls_token = nn.Parameter(
            torch.empty(1, 1, d_model)
        )
        self.mask_token = nn.Parameter(
            torch.empty(1, 1, d_model)
        )
        nn.init.uniform_(self.cls_token, -bound, bound)
        nn.init.uniform_(self.mask_token, -bound, bound)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)

        self.projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, out_dim),
        )

        self.numeric_head = (
            nn.Linear(d_model, 1) if self.num_numeric > 0 else None
        )
        self.categorical_heads = nn.ModuleList([
            nn.Linear(d_model, cardinality)
            for cardinality in cardinalities
        ])

    def forward(
        self,
        x_num,
        x_cat,
        mask_positions=None,
        return_tokens=False,
        return_details=False,
    ):
        """Encode preprocessed numeric and categorical patient features."""
        batch_size = x_num.shape[0]
        device = x_num.device

        if x_num.shape[1] != self.num_numeric:
            raise ValueError(
                f"Expected {self.num_numeric} numeric features, "
                f"got {x_num.shape[1]}"
            )
        if x_cat.shape[1] != self.num_categorical:
            raise ValueError(
                f"Expected {self.num_categorical} categorical features, "
                f"got {x_cat.shape[1]}"
            )

        if self.num_numeric:
            num_tokens = (
                x_num.unsqueeze(-1) * self.num_weight
                + self.num_bias
            )
        else:
            num_tokens = x_num.new_zeros(batch_size, 0, self.num_weight.shape[1])

        if self.num_categorical:
            cat_tokens = torch.stack([
                embedding(x_cat[:, i])
                for i, embedding in enumerate(self.cat_embeddings)
            ], dim=1)
        else:
            cat_tokens = x_cat.new_zeros(
                batch_size,
                0,
                self.feature_embedding.embedding_dim,
            )

        tokens = torch.cat([num_tokens, cat_tokens], dim=1)

        if mask_positions is not None:
            mask = torch.as_tensor(mask_positions, device=device)
            if mask.dtype != torch.bool:
                mask = mask != 0

            if mask.ndim == 1:
                if mask.numel() == self.num_features:
                    mask = mask.unsqueeze(0).expand(batch_size, -1)
                else:
                    raise ValueError(
                        "mask_positions must have shape (B, num_features)"
                    )
            if mask.shape != (batch_size, self.num_features):
                raise ValueError(
                    "mask_positions must have shape "
                    f"(B, {self.num_features})"
                )

            mask_token = self.mask_token.expand_as(tokens)
            tokens = torch.where(mask.unsqueeze(-1), mask_token, tokens)

        feature_ids = torch.arange(self.num_features, device=device)
        tokens = tokens + self.feature_embedding(feature_ids).unsqueeze(0)

        domain_ids = torch.cat([
            self.numeric_domains,
            self.categorical_domains,
        ])
        tokens = tokens + self.domain_embedding(domain_ids).unsqueeze(0)

        cls = self.cls_token.expand(batch_size, -1, -1)
        hidden = self.transformer(torch.cat([cls, tokens], dim=1))
        hidden = self.norm(hidden)

        embedding = self.projection(hidden[:, 0])

        if return_tokens or return_details:
            feature_hidden = hidden[:, 1:]

            numeric_predictions = None
            if self.num_numeric:
                numeric_predictions = self.numeric_head(
                    feature_hidden[:, :self.num_numeric]
                ).squeeze(-1)

            categorical_predictions = []
            if self.num_categorical:
                cat_hidden = feature_hidden[:, self.num_numeric:]
                categorical_predictions = [
                    head(cat_hidden[:, i])
                    for i, head in enumerate(self.categorical_heads)
                ]

            return {
                "embedding": embedding,
                "features": feature_hidden,
                "numeric_predictions": numeric_predictions,
                "categorical_predictions": categorical_predictions,
            }

        return embedding

    def random_mask(self, batch_size, mask_prob=0.15, generator=None):
        """Create random boolean masks for masked-feature pretraining."""
        device = self.feature_embedding.weight.device
        if mask_prob < 0 or mask_prob > 1:
            raise ValueError("mask_prob must be between 0 and 1")

        rand = torch.rand(
            batch_size,
            self.num_features,
            device=device,
            generator=generator,
        )
        return rand < mask_prob

    def reconstruction_loss(
        self,
        x_num,
        x_cat,
        details,
        mask_positions,
        numeric_weight=1.0,
        categorical_weight=1.0,
    ):
        """Masked reconstruction loss; call after forward(return_details=True)."""
        loss = x_num.new_zeros(())

        if self.num_numeric:
            numeric_mask = mask_positions[:, :self.num_numeric]
            if numeric_mask.any():
                prediction = details["numeric_predictions"]
                loss = loss + numeric_weight * F.mse_loss(
                    prediction[numeric_mask],
                    x_num[numeric_mask],
                )

        if self.num_categorical:
            cat_mask = mask_positions[:, self.num_numeric:]
            for i, logits in enumerate(details["categorical_predictions"]):
                feature_mask = cat_mask[:, i]
                if feature_mask.any():
                    loss = loss + categorical_weight * F.cross_entropy(
                        logits[feature_mask],
                        x_cat[feature_mask, i],
                    )

        return loss
