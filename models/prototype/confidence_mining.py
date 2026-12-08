
import torch
import torch.nn as nn


class ConfidenceAwareSemanticRegionMining(nn.Module):
    """
    Confidence-aware Semantic Region Mining (CSRM).

    Dual-threshold semantic region mining with
    optional absolute prototype similarity constraints.

    Required DCPM outputs:
        fg_score: [B, H, W]
        bg_score: [B, H, W]
        vehicle_response: [B, H, W]

    Outputs:
        Reliable foreground/background masks,
        uncertain mask and continuous confidence weights.
    """

    def __init__(
        self,
        fg_response_threshold=0.65,
        bg_response_threshold=0.35,
        fg_similarity_threshold=0.50,
        bg_similarity_threshold=0.50,
        use_similarity_constraint=False,
    ):
        super().__init__()

        if not (
            0.0 <= bg_response_threshold
            < fg_response_threshold <= 1.0
        ):
            raise ValueError(
                "Expected 0 <= bg_threshold "
                "< fg_threshold <= 1."
            )

        if not -1.0 <= fg_similarity_threshold <= 1.0:
            raise ValueError(
                "Invalid foreground similarity threshold."
            )

        if not -1.0 <= bg_similarity_threshold <= 1.0:
            raise ValueError(
                "Invalid background similarity threshold."
            )

        self.fg_response_threshold = float(
            fg_response_threshold
        )

        self.bg_response_threshold = float(
            bg_response_threshold
        )

        self.fg_similarity_threshold = float(
            fg_similarity_threshold
        )

        self.bg_similarity_threshold = float(
            bg_similarity_threshold
        )

        self.use_similarity_constraint = bool(
            use_similarity_constraint
        )

    @staticmethod
    def _validate_map(name, value, reference_shape):
        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor."
            )

        if value.ndim != 3:
            raise ValueError(
                f"{name} must have shape [B, H, W]."
            )

        if value.shape != reference_shape:
            raise ValueError(
                f"{name} shape mismatch."
            )

        if not torch.isfinite(value).all():
            raise ValueError(
                f"{name} contains non-finite values."
            )

    @torch.no_grad()
    def forward(self, matching_results):

        # ==========================================
        # 1. Read DCPM matching results
        # ==========================================

        fg_score = matching_results["fg_score"]
        bg_score = matching_results["bg_score"]
        response = matching_results["vehicle_response"]

        if not isinstance(response, torch.Tensor):
            raise TypeError(
                "vehicle_response must be a tensor."
            )

        self._validate_map(
            "vehicle_response",
            response,
            response.shape,
        )

        self._validate_map(
            "fg_score",
            fg_score,
            response.shape,
        )

        self._validate_map(
            "bg_score",
            bg_score,
            response.shape,
        )

        if response.numel() == 0:
            raise ValueError("Empty matching maps.")

        if not (
            fg_score.device
            == bg_score.device
            == response.device
        ):
            raise ValueError("Matching map device mismatch.")

        fg_score = fg_score.float().clamp(-1.0, 1.0)
        bg_score = bg_score.float().clamp(-1.0, 1.0)
        response = response.float().clamp(0.0, 1.0)

        # ==========================================
        # 2. Relative semantic response constraints
        # ==========================================

        fg_response_mask = (
            response >= self.fg_response_threshold
        )

        bg_response_mask = (
            response <= self.bg_response_threshold
        )

        # ==========================================
        # 3. Optional absolute similarity constraints
        # ==========================================

        fg_similarity_mask = (
            fg_score >= self.fg_similarity_threshold
        )

        bg_similarity_mask = (
            bg_score >= self.bg_similarity_threshold
        )

        if self.use_similarity_constraint:

            fg_mask = (
                fg_response_mask
                & fg_similarity_mask
            )

            bg_mask = (
                bg_response_mask
                & bg_similarity_mask
            )

        else:

            fg_mask = fg_response_mask
            bg_mask = bg_response_mask

        # ==========================================
        # 4. Uncertain region generation
        # ==========================================

        if (fg_mask & bg_mask).any():
            raise RuntimeError(
                "CSRM produced overlapping FG/BG masks."
            )

        uncertain_mask = ~(fg_mask | bg_mask)

        # ==========================================
        # 5. Continuous confidence estimation
        # ==========================================

        fg_confidence = response

        bg_confidence = 1.0 - response

        fg_weights = (
            fg_confidence * fg_mask.float()
        )

        bg_weights = (
            bg_confidence * bg_mask.float()
        )

        # ==========================================
        # 6. Return semantic mining results
        # ==========================================

        return {
            "fg_confidence": fg_confidence,
            "bg_confidence": bg_confidence,

            "fg_response_mask": fg_response_mask,
            "bg_response_mask": bg_response_mask,

            "fg_similarity_mask": fg_similarity_mask,
            "bg_similarity_mask": bg_similarity_mask,

            "fg_mask": fg_mask,
            "bg_mask": bg_mask,
            "uncertain_mask": uncertain_mask,

            "fg_weights": fg_weights,
            "bg_weights": bg_weights,

            "fg_ratio": fg_mask.float().mean(),
            "bg_ratio": bg_mask.float().mean(),
            "uncertain_ratio": (
                uncertain_mask.float().mean()
            ),
        }