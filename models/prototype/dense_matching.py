
import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseCrossModalPrototypeMatching(nn.Module):
    """
    Dense Cross-modal Prototype Matching (DCPM)

    Inputs:
        ir_features:   [B, D, H, W]
        fg_prototypes: [Kf, D]
        bg_prototypes: [Kb, D] or None

    Outputs:
        Dense similarity maps,
        aggregated semantic scores,
        foreground-background margin,
        vehicle semantic response.
    """

    def __init__(
        self,
        aggregation="max",
        topk=2,
        aggregation_temperature=0.1,
        response_temperature=0.1,
        eps=1e-6
    ):
        super().__init__()

        valid_methods = [
            "max", "mean", "topk", "soft"
        ]

        if aggregation not in valid_methods:
            raise ValueError(
                f"Unsupported aggregation: {aggregation}"
            )

        if topk < 1:
            raise ValueError("topk must be positive.")

        if aggregation_temperature <= 0:
            raise ValueError(
                "aggregation_temperature must be positive."
            )

        if response_temperature <= 0:
            raise ValueError(
                "response_temperature must be positive."
            )

        self.aggregation = aggregation
        self.topk = topk

        self.aggregation_temperature = (
            aggregation_temperature
        )

        self.response_temperature = (
            response_temperature
        )

        self.eps = eps

    # ==========================================
    # 2.3 Multi-Prototype Similarity Aggregation
    # ==========================================

    def aggregate_similarity(self, similarity):

        # similarity: [B, K, H, W]

        if self.aggregation == "max":

            return similarity.max(dim=1).values

        elif self.aggregation == "mean":

            return similarity.mean(dim=1)

        elif self.aggregation == "topk":

            k = min(
                self.topk,
                similarity.shape[1]
            )

            values = torch.topk(
                similarity,
                k=k,
                dim=1
            ).values

            return values.mean(dim=1)

        elif self.aggregation == "soft":

            weights = torch.softmax(
                similarity
                / self.aggregation_temperature,
                dim=1
            )

            return (
                weights * similarity
            ).sum(dim=1)

        raise RuntimeError("Invalid aggregation.")

    # ==========================================
    # Input validation
    # ==========================================

    def validate_prototypes(
        self,
        prototypes,
        feature_dim,
        name
    ):

        if prototypes.ndim != 2:
            raise ValueError(
                f"{name} must have shape [K, D]."
            )

        if prototypes.shape[0] == 0:
            raise ValueError(
                f"{name} cannot be empty."
            )

        if prototypes.shape[1] != feature_dim:
            raise ValueError(
                f"{name} feature dimension mismatch."
            )

        if not torch.isfinite(prototypes).all():
            raise ValueError(
                f"{name} contains non-finite values."
            )

        if (
            prototypes.float().norm(dim=1)
            <= self.eps
        ).any():
            raise ValueError(
                f"{name} contains zero-norm prototypes."
            )

    # ==========================================
    # Forward
    # ==========================================

    def forward(
        self,
        ir_features,
        fg_prototypes,
        bg_prototypes=None
    ):

        if ir_features.ndim != 4:
            raise ValueError(
                "IR features must have shape [B, D, H, W]."
            )

        B, D, H, W = ir_features.shape

        self.validate_prototypes(
            fg_prototypes,
            D,
            "Foreground prototypes"
        )

        if bg_prototypes is not None:

            self.validate_prototypes(
                bg_prototypes,
                D,
                "Background prototypes"
            )

        # Use FP32 for cosine similarity
        # even when AMP is enabled.

        with torch.autocast(
            device_type=ir_features.device.type,
            enabled=False
        ):

            # ==================================
            # 2.1 Feature Normalization
            # ==================================

            ir_features = ir_features.float()

            fg_prototypes = fg_prototypes.detach().to(
                device=ir_features.device,
                dtype=torch.float32
            )

            ir_features = F.normalize(
                ir_features,
                p=2,
                dim=1,
                eps=self.eps
            )

            fg_prototypes = F.normalize(
                fg_prototypes,
                p=2,
                dim=1,
                eps=self.eps
            )

            # ==================================
            # 2.2 Foreground Prototype Matching
            # ==================================

            fg_similarity = torch.einsum(
                "bdhw,kd->bkhw",
                ir_features,
                fg_prototypes
            )

            fg_score = self.aggregate_similarity(
                fg_similarity
            )

            fg_indices = fg_similarity.argmax(
                dim=1
            )

            # ==================================
            # Foreground-only ablation
            # ==================================

            if bg_prototypes is None:

                vehicle_response = torch.sigmoid(
                    fg_score
                    / self.response_temperature
                )

                return {
                    "fg_similarity": fg_similarity,
                    "bg_similarity": None,

                    "fg_score": fg_score,
                    "bg_score": None,

                    "semantic_margin": None,

                    "vehicle_response":
                        vehicle_response,

                    "background_response": None,

                    "fg_indices": fg_indices,
                    "bg_indices": None,

                    "matching_mode": "fg_only"
                }

            # ==================================
            # 2.2 Background Prototype Matching
            # ==================================

            bg_prototypes = bg_prototypes.detach().to(
                device=ir_features.device,
                dtype=torch.float32
            )

            bg_prototypes = F.normalize(
                bg_prototypes,
                p=2,
                dim=1,
                eps=self.eps
            )

            bg_similarity = torch.einsum(
                "bdhw,kd->bkhw",
                ir_features,
                bg_prototypes
            )

            bg_score = self.aggregate_similarity(
                bg_similarity
            )

            bg_indices = bg_similarity.argmax(
                dim=1
            )

            # ==================================
            # 2.4 FG-BG Competitive Matching
            # ==================================

            semantic_margin = (
                fg_score - bg_score
            )

            vehicle_response = torch.sigmoid(
                semantic_margin
                / self.response_temperature
            )

            background_response = (
                1.0 - vehicle_response
            )

        return {

            "fg_similarity": fg_similarity,

            "bg_similarity": bg_similarity,

            "fg_score": fg_score,

            "bg_score": bg_score,

            "semantic_margin": semantic_margin,

            "vehicle_response": vehicle_response,

            "background_response":
                background_response,

            "fg_indices": fg_indices,

            "bg_indices": bg_indices,

            "matching_mode": "fg_bg"
        }