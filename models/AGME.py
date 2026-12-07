
import torch
import torch.nn as nn


class AGME(nn.Module):
    """
    Adaptive Gated Modality Embedding

    Input:
        x: [B, N, C]
        modality: "rgb" or "ir"

    Output:
        Dynamic modality embedding: [B, 1, C]
    """

    def __init__(
        self,
        embed_dim=384,
        reduction=16
    ):
        super().__init__()

        self.embed_dim = embed_dim

        hidden_dim = max(
            embed_dim // reduction, 1
        )

        # 1. Modality-specific prior embeddings
        self.modality_embed = nn.Parameter(
            torch.zeros(2, embed_dim)
        )

        self.modality_to_idx = {
            "rgb": 0,
            "ir": 1
        }

        # 2. Shared adaptive gating network
        self.gate = nn.Sequential(

            nn.Linear(
                embed_dim,
                hidden_dim
            ),

            nn.GELU(),

            nn.Linear(
                hidden_dim,
                embed_dim
            ),

            nn.Sigmoid()
        )

        self._init_weights()

    def _init_weights(self):

        # Zero-initialized modality priors
        nn.init.zeros_(self.modality_embed)

        # Xavier initialization for shared MLP
        for module in self.gate.modules():

            if isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(
                    module.weight
                )

                nn.init.zeros_(
                    module.bias
                )

    def forward(
        self,
        x,
        modality="rgb"
    ):

        modality = modality.lower()

        if modality not in self.modality_to_idx:

            raise ValueError(
                f"Unsupported modality: {modality}"
            )

        if x.ndim != 3 or x.shape[-1] != self.embed_dim:

            raise ValueError(
                f"Expected [B, N, {self.embed_dim}], "
                f"got {tuple(x.shape)}"
            )

        # ------------------------------------------
        # 1. Global Average Pooling
        # [B, N, C] -> [B, C]
        # ------------------------------------------

        global_feat = x.mean(dim=1)

        # ------------------------------------------
        # 2. Adaptive channel-wise gating
        # [B, C] -> [B, C]
        # ------------------------------------------

        alpha = self.gate(global_feat)

        # ------------------------------------------
        # 3. Select modality-specific prior
        # [C] -> [1, C]
        # ------------------------------------------

        modality_idx = self.modality_to_idx[
            modality
        ]

        prior = self.modality_embed[
            modality_idx
        ].unsqueeze(0)

        # ------------------------------------------
        # 4. Dynamic modality embedding
        # [B, C]
        # ------------------------------------------

        dynamic_embed = alpha * prior

        # ------------------------------------------
        # 5. Broadcast along token dimension
        # [B, 1, C]
        # ------------------------------------------

        return dynamic_embed.unsqueeze(1)