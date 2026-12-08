
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveMultiPrototypeKnowledgeTransfer(nn.Module):
    """
    Adaptive Multi-Prototype Knowledge Transfer (AMPKT).

    Inputs:
        ir_features:   [B, D, H, W]
        fg_prototypes: [K, D]
        fg_similarity: [B, K, H, W]
        fg_mask:       [B, H, W]
        fg_weights:    [B, H, W]

    Outputs:
        Confidence-weighted prototype transfer loss,
        adaptive prototype weights and statistics.
    """

    def __init__(
        self,
        prototype_temperature=0.10,
        eps=1e-6,
    ):
        super().__init__()

        if (
            not math.isfinite(prototype_temperature)
            or prototype_temperature <= 0
        ):
            raise ValueError(
                "prototype_temperature must be positive."
            )

        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive.")

        self.prototype_temperature = float(
            prototype_temperature
        )

        self.eps = float(eps)

    def forward(
        self,
        ir_features,
        fg_prototypes,
        matching_results,
        mining_results,
    ):

        # ==========================================
        # 1. Read DCPM and CSRM outputs
        # ==========================================

        fg_similarity = matching_results[
            "fg_similarity"
        ]

        fg_mask = mining_results["fg_mask"]

        fg_weights = mining_results["fg_weights"]

        # ==========================================
        # 2. Input validation
        # ==========================================

        if ir_features.ndim != 4:
            raise ValueError(
                "IR features must have shape [B, D, H, W]."
            )

        B, D, H, W = ir_features.shape

        if ir_features.numel() == 0:
            raise ValueError("Empty IR features.")

        if fg_prototypes.ndim != 2:
            raise ValueError(
                "FG prototypes must have shape [K, D]."
            )

        K = fg_prototypes.shape[0]

        if K == 0 or fg_prototypes.shape[1] != D:
            raise ValueError(
                "Invalid foreground prototype shape."
            )

        if fg_similarity.shape != (B, K, H, W):
            raise ValueError(
                "Foreground similarity shape mismatch."
            )

        if fg_mask.shape != (B, H, W):
            raise ValueError(
                "Foreground mask shape mismatch."
            )

        if fg_weights.shape != (B, H, W):
            raise ValueError(
                "Foreground weights shape mismatch."
            )

        if fg_mask.dtype != torch.bool:
            raise TypeError(
                "Foreground mask must be boolean."
            )

        for tensor in [
            ir_features,
            fg_prototypes,
            fg_similarity,
            fg_weights,
        ]:
            if not torch.isfinite(tensor).all():
                raise ValueError(
                    "Non-finite AMPKT input."
                )

        for tensor in [
            fg_similarity,
            fg_mask,
            fg_weights,
        ]:
            if tensor.device != ir_features.device:
                raise ValueError(
                    "AMPKT input device mismatch."
                )

        if (
            (fg_weights < 0).any()
            or (fg_weights > 1).any()
        ):
            raise ValueError(
                "FG weights must be in [0, 1]."
            )

        # ==========================================
        # 3. Select reliable foreground tokens
        # ==========================================

        with torch.autocast(
            device_type=ir_features.device.type,
            enabled=False,
        ):

            # Keep gradients for IR features.
            # [B, D, H, W] -> [B, H, W, D]

            ir_tokens = ir_features.float().permute(
                0, 2, 3, 1
            )

            fg_mask = fg_mask.detach()

            selected_features = ir_tokens[fg_mask]

            selected_weights = (
                fg_weights.detach().float()[fg_mask]
            )

            num_fg_tokens = selected_features.shape[0]

            # ======================================
            # 4. Handle empty foreground regions
            # ======================================

            if num_fg_tokens == 0:

                # Graph-connected zero loss.
                loss_proto = (
                    ir_features.float().sum() * 0.0
                )

                return {
                    "loss_proto": loss_proto,
                    "num_fg_tokens": 0,
                    "weight_sum": 0.0,
                    "mean_cosine_similarity": 0.0,
                    "mean_transfer_distance": 0.0,
                    "mean_max_prototype_weight": 0.0,

                    "prototype_weights":
                        ir_tokens.new_zeros((0, K)),

                    "adaptive_references":
                        ir_tokens.new_zeros((0, D)),

                    "mean_prototype_weights":
                        ir_tokens.new_zeros(K),
                }

            # ======================================
            # 5. Adaptive prototype aggregation
            # ======================================

            # All semantic targets are detached.

            with torch.no_grad():

                prototypes = fg_prototypes.detach().to(
                    device=ir_features.device,
                    dtype=torch.float32,
                )

                if (
                    prototypes.norm(dim=1) <= self.eps
                ).any():
                    raise ValueError(
                        "Zero-norm foreground prototype."
                    )

                prototypes = F.normalize(
                    prototypes,
                    p=2,
                    dim=1,
                    eps=self.eps,
                )

                # [B, K, H, W] -> [B, H, W, K]
                # -> [N_fg, K]

                selected_similarity = (
                    fg_similarity.detach()
                    .float()
                    .permute(0, 2, 3, 1)[fg_mask]
                )

                # Adaptive matching weights
                # a_ik = softmax(s_ik / tau_p)

                prototype_weights = torch.softmax(
                    selected_similarity
                    / self.prototype_temperature,
                    dim=1,
                )

                # Adaptive semantic references
                # [N_fg, K] @ [K, D] -> [N_fg, D]

                adaptive_references = (
                    prototype_weights @ prototypes
                )

                if (
                    adaptive_references.norm(dim=1)
                    <= self.eps
                ).any():
                    raise ValueError(
                        "Zero-norm adaptive reference."
                    )

            # ======================================
            # 6. Confidence-weighted transfer loss
            # ======================================

            cosine_similarity = F.cosine_similarity(
                selected_features,
                adaptive_references.detach(),
                dim=1,
                eps=self.eps,
            ).clamp(-1.0, 1.0)

            transfer_distance = (
                1.0 - cosine_similarity
            )

            weight_sum = selected_weights.sum()

            loss_proto = (
                selected_weights * transfer_distance
            ).sum() / (
                weight_sum + self.eps
            )

        # ==========================================
        # 7. Return loss and diagnostic statistics
        # ==========================================

        return {
            "loss_proto": loss_proto,

            "num_fg_tokens": num_fg_tokens,

            "weight_sum":
                weight_sum.detach().item(),

            "mean_cosine_similarity":
                cosine_similarity.detach().mean().item(),

            "mean_transfer_distance":
                transfer_distance.detach().mean().item(),

            "mean_max_prototype_weight":
                prototype_weights.max(dim=1)
                .values.mean().item(),

            "prototype_weights":
                prototype_weights.detach(),

            "adaptive_references":
                adaptive_references.detach(),

            "mean_prototype_weights":
                prototype_weights.mean(dim=0).detach(),
        }