
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForegroundBackgroundSemanticDiscrimination(nn.Module):
    """
    Foreground-Background Semantic Discrimination (FGSD).

    Input:
        ir_features:   [B, D, H, W]
        fg_prototypes: [Kf, D]
        bg_prototypes: [Kb, D]
        mining_results: CSRM outputs

    Output:
        Confidence-weighted semantic discrimination loss
        and diagnostic statistics.
    """

    def __init__(
    self,
    discrimination_temperature=0.10,
    eps=1e-6,
    loss_mode="global",
):
        super().__init__()

        if (
            not math.isfinite(discrimination_temperature)
            or discrimination_temperature <= 0
        ):
            raise ValueError(
                "discrimination_temperature must be "
                "finite and positive."
            )

        if not math.isfinite(eps) or eps <= 0:
            raise ValueError(
                "eps must be finite and positive."
            )

        self.discrimination_temperature = (
            discrimination_temperature
        )
        self.eps = eps

        if loss_mode not in ["global", "balanced"]:
            raise ValueError(
                "loss_mode must be 'global' or 'balanced'."
            )

        self.loss_mode = loss_mode

    def forward(
        self,
        ir_features,
        fg_prototypes,
        bg_prototypes,
        mining_results,
    ):

        # ==========================================
        # 1. Read CSRM mining results
        # ==========================================

        fg_mask = mining_results["fg_mask"]
        bg_mask = mining_results["bg_mask"]

        fg_weights = mining_results["fg_weights"]
        bg_weights = mining_results["bg_weights"]

        # ==========================================
        # 2. Input validation
        # ==========================================

        if ir_features.ndim != 4:
            raise ValueError(
                "ir_features must have shape [B, D, H, W]."
            )

        B, D, H, W = ir_features.shape

        if min(B, D, H, W) <= 0:
            raise ValueError("Empty IR features.")

        for prototypes in [fg_prototypes, bg_prototypes]:

            if prototypes.ndim != 2:
                raise ValueError(
                    "Prototypes must have shape [K, D]."
                )

            if prototypes.shape[0] == 0:
                raise ValueError("Empty prototype set.")

            if prototypes.shape[1] != D:
                raise ValueError(
                    "Prototype feature dimension mismatch."
                )

            if not torch.isfinite(prototypes).all():
                raise ValueError("Non-finite prototypes.")

        for mask in [fg_mask, bg_mask]:

            if mask.shape != (B, H, W):
                raise ValueError("Mask shape mismatch.")

            if mask.dtype != torch.bool:
                raise ValueError("Masks must be boolean.")

            if mask.device != ir_features.device:
                raise ValueError("Mask device mismatch.")

        for weights in [fg_weights, bg_weights]:

            if weights.shape != (B, H, W):
                raise ValueError("Weight shape mismatch.")

            if weights.device != ir_features.device:
                raise ValueError("Weight device mismatch.")

            if not torch.isfinite(weights).all():
                raise ValueError("Non-finite weights.")

            if ((weights < 0) | (weights > 1)).any():
                raise ValueError(
                    "Confidence weights must be in [0, 1]."
                )

        if (fg_mask & bg_mask).any():
            raise ValueError(
                "Foreground and background masks overlap."
            )

        if not torch.isfinite(ir_features).all():
            raise ValueError("Non-finite IR features.")

        # ==========================================
        # 3. Select reliable semantic regions
        # ==========================================

        fg_mask = fg_mask.detach()
        bg_mask = bg_mask.detach()

        reliable_mask = fg_mask | bg_mask

        num_fg_tokens = int(fg_mask.sum().item())
        num_bg_tokens = int(bg_mask.sum().item())

        num_reliable_tokens = (
            num_fg_tokens + num_bg_tokens
        )

        # Use FP32 for numerical stability.
        with torch.autocast(
            device_type=ir_features.device.type,
            enabled=False,
        ):

            ir_tokens = (
                ir_features.float()
                .permute(0, 2, 3, 1)
            )

            # ======================================
            # 4. Handle empty reliable regions
            # ======================================

            if num_reliable_tokens == 0:

                loss_fb = ir_features.float().sum() * 0.0

                return {
                    "loss_fb": loss_fb,
                    "loss_mode": self.loss_mode,

                    "loss_global": 0.0,

                    "loss_balanced": 0.0,
                    "num_fg_tokens": 0,
                    "num_bg_tokens": 0,
                    "num_reliable_tokens": 0,
                    "weight_sum": 0.0,
                    "fg_weight_sum": 0.0,
                    "bg_weight_sum": 0.0,
                    "mean_fg_probability": 0.0,
                    "mean_bg_probability": 0.0,
                    "mean_fg_loss": 0.0,
                    "mean_bg_loss": 0.0,
                    "fg_loss_contribution": 0.0,
                    "bg_loss_contribution": 0.0,
                    "fg_probabilities": (
                        ir_tokens.new_zeros((0,))
                    ),
                    "bg_probabilities": (
                        ir_tokens.new_zeros((0,))
                    ),
                }

            selected_features = ir_tokens[reliable_mask]

            # ======================================
            # 5. Construct pseudo labels and weights
            # ======================================

            pseudo_labels = (
                fg_mask[reliable_mask].float()
            )

            confidence_weights = torch.where(
                fg_mask,
                fg_weights.detach().float(),
                bg_weights.detach().float(),
            )

            selected_weights = (
                confidence_weights[reliable_mask]
            )

            # ======================================
            # 6. Normalize features and prototypes
            # ======================================

            selected_features = F.normalize(
                selected_features,
                p=2,
                dim=1,
                eps=self.eps,
            )

            with torch.no_grad():

                fg_prototypes = (
                    fg_prototypes.detach().to(
                        device=ir_features.device,
                        dtype=torch.float32,
                    )
                )

                bg_prototypes = (
                    bg_prototypes.detach().to(
                        device=ir_features.device,
                        dtype=torch.float32,
                    )
                )

                for prototypes in [
                    fg_prototypes,
                    bg_prototypes,
                ]:
                    if (
                        prototypes.norm(dim=1) <= self.eps
                    ).any():
                        raise ValueError(
                            "Zero-norm prototype detected."
                        )

                fg_prototypes = F.normalize(
                    fg_prototypes,
                    p=2,
                    dim=1,
                    eps=self.eps,
                )

                bg_prototypes = F.normalize(
                    bg_prototypes,
                    p=2,
                    dim=1,
                    eps=self.eps,
                )

            # ======================================
            # 7. Differentiable prototype similarity
            # ======================================

            fg_similarity = (
                selected_features @ fg_prototypes.T
            ).clamp(-1.0, 1.0)

            bg_similarity = (
                selected_features @ bg_prototypes.T
            ).clamp(-1.0, 1.0)

            # ======================================
            # 8. Log-mean-exp semantic aggregation
            # ======================================

            tau = self.discrimination_temperature

            Kf = fg_prototypes.shape[0]
            Kb = bg_prototypes.shape[0]

            fg_log_response = (
                torch.logsumexp(
                    fg_similarity / tau,
                    dim=1,
                )
                - math.log(Kf)
            )

            bg_log_response = (
                torch.logsumexp(
                    bg_similarity / tau,
                    dim=1,
                )
                - math.log(Kb)
            )

            # ======================================
            # 9. Relative semantic logits
            # ======================================

            semantic_logits = (
                fg_log_response - bg_log_response
            )

            
            # ======================================
            # 10. Semantic discrimination loss
            # ======================================

            token_loss = (
                F.binary_cross_entropy_with_logits(
                    semantic_logits,
                    pseudo_labels,
                    reduction="none",
                )
            )

            weighted_token_loss = (
                selected_weights * token_loss
            )

            weight_sum = selected_weights.sum()

            selected_fg_mask = pseudo_labels == 1
            selected_bg_mask = pseudo_labels == 0

            fg_weight_sum = selected_weights[
                selected_fg_mask
            ].sum()

            bg_weight_sum = selected_weights[
                selected_bg_mask
            ].sum()

            fg_loss_sum = weighted_token_loss[
                selected_fg_mask
            ].sum()

            bg_loss_sum = weighted_token_loss[
                selected_bg_mask
            ].sum()

            mean_fg_loss = (
                fg_loss_sum
                / (fg_weight_sum + self.eps)
            )

            mean_bg_loss = (
                bg_loss_sum
                / (bg_weight_sum + self.eps)
            )

            # Original global normalization
            loss_global = (
                weighted_token_loss.sum()
                / (weight_sum + self.eps)
            )

            # Class-balanced normalization
            has_fg = fg_weight_sum.item() > 0
            has_bg = bg_weight_sum.item() > 0

            active_classes = int(has_fg) + int(has_bg)

            if active_classes > 0:

                loss_balanced = (
                    mean_fg_loss + mean_bg_loss
                ) / active_classes

            else:

                loss_balanced = (
                    selected_features.sum() * 0.0
                )

            # Select optimization objective
            if self.loss_mode == "global":

                loss_fb = loss_global

                fg_loss_contribution = (
                    fg_loss_sum
                    / (weight_sum + self.eps)
                )

                bg_loss_contribution = (
                    bg_loss_sum
                    / (weight_sum + self.eps)
                )

            else:

                loss_fb = loss_balanced

                denominator = max(active_classes, 1)

                fg_loss_contribution = (
                    mean_fg_loss / denominator
                )

                bg_loss_contribution = (
                    mean_bg_loss / denominator
                )

            if not torch.isfinite(loss_fb):
                raise ValueError(
                    "Non-finite semantic discrimination loss."
                )

            # ======================================
            # 11. Diagnostic statistics
            # ======================================

            
            # ======================================
            # 11. Diagnostic statistics
            # ======================================

            with torch.no_grad():

                fg_probabilities = torch.sigmoid(
                    semantic_logits.detach()
                )

                bg_probabilities = torch.sigmoid(
                    -semantic_logits.detach()
                )

                mean_fg_probability = (
                    fg_probabilities[
                        selected_fg_mask
                    ].mean().item()
                    if num_fg_tokens > 0
                    else 0.0
                )

                mean_bg_probability = (
                    bg_probabilities[
                        selected_bg_mask
                    ].mean().item()
                    if num_bg_tokens > 0
                    else 0.0
                )

        # ==========================================
        # 12. Return loss and statistics
        # ==========================================

        return {
            "loss_fb": loss_fb,

            "loss_mode": self.loss_mode,

            "loss_global": loss_global.detach().item(),

            "loss_balanced": loss_balanced.detach().item(),

            "num_fg_tokens": num_fg_tokens,
            "num_bg_tokens": num_bg_tokens,
            "num_reliable_tokens": num_reliable_tokens,

            "weight_sum": weight_sum.detach().item(),

            "fg_weight_sum": fg_weight_sum.item(),
            "bg_weight_sum": bg_weight_sum.item(),

            "mean_fg_probability": mean_fg_probability,
            "mean_bg_probability": mean_bg_probability,

            "mean_fg_loss": mean_fg_loss.item(),
            "mean_bg_loss": mean_bg_loss.item(),

            "fg_loss_contribution": (
                fg_loss_contribution.item()
            ),

            "bg_loss_contribution": (
                bg_loss_contribution.item()
            ),

            "fg_probabilities": fg_probabilities.detach(),
            "bg_probabilities": bg_probabilities.detach(),
        }