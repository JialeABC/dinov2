
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForegroundBackgroundRegionSampler(nn.Module):
    """
    GT-guided foreground-background patch sampling.

    Input:
        features: [B, D, H_patch, W_patch]
        gt_boxes: list of [N_i, 4], pixel xyxy
        image_size: (H, W)

    Output:
        foreground_features: [N_fg, D]
        background_features: [N_bg, D]
        coverage_maps: [B, H_patch, W_patch]
        foreground_masks: [B, H_patch, W_patch]
        background_masks: [B, H_patch, W_patch]
        ambiguous_masks: [B, H_patch, W_patch]
    """

    def __init__(
        self,
        patch_size=14,
        fg_threshold=0.3,
        bg_threshold=0.0,
        bg_expand_ratio=1.2,
        max_bg_per_image=64,
        seed=42
    ):
        super().__init__()

        if patch_size <= 0:
            raise ValueError("patch_size must be positive.")

        if not 0 <= bg_threshold < fg_threshold <= 1:
            raise ValueError(
                "Expected 0 <= bg_threshold "
                "< fg_threshold <= 1."
            )

        if bg_expand_ratio < 1.0:
            raise ValueError(
                "bg_expand_ratio must be >= 1."
            )

        if max_bg_per_image is not None:
            if max_bg_per_image < 1:
                raise ValueError(
                    "max_bg_per_image must be positive."
                )

        self.patch_size = patch_size
        self.fg_threshold = fg_threshold
        self.bg_threshold = bg_threshold
        self.bg_expand_ratio = bg_expand_ratio
        self.max_bg_per_image = max_bg_per_image

        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)

    @staticmethod
    def prepare_boxes(boxes, image_size):

        H, W = image_size

        boxes = boxes.detach().to(
            device="cpu",
            dtype=torch.float32
        ).clone()

        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError(
                "GT boxes must have shape [N, 4]."
            )

        if not torch.isfinite(boxes).all():
            raise ValueError("Non-finite GT boxes.")

        boxes[:, 0::2].clamp_(0, W)
        boxes[:, 1::2].clamp_(0, H)

        valid = (
            (boxes[:, 2] > boxes[:, 0]) &
            (boxes[:, 3] > boxes[:, 1])
        )

        return boxes[valid]

    @staticmethod
    def expand_boxes(boxes, ratio):

        centers = (
            boxes[:, :2] + boxes[:, 2:]
        ) / 2.0

        half_sizes = (
            boxes[:, 2:] - boxes[:, :2]
        ) * ratio / 2.0

        expanded_boxes = torch.cat(
            [
                centers - half_sizes,
                centers + half_sizes
            ],
            dim=1
        )

        return expanded_boxes

    @staticmethod
    def boxes_to_mask(boxes, image_size):
        """
        Convert the union of GT boxes into
        a binary pixel-level mask.
        """

        H, W = image_size

        mask = torch.zeros(
            H, W,
            dtype=torch.float32
        )

        for box in boxes.tolist():

            x1, y1, x2, y2 = box

            x1 = max(0, math.floor(x1))
            y1 = max(0, math.floor(y1))

            x2 = min(W, math.ceil(x2))
            y2 = min(H, math.ceil(y2))

            if x2 > x1 and y2 > y1:

                mask[y1:y2, x1:x2] = 1.0

        return mask

    def compute_patch_coverage(
        self,
        boxes,
        image_size
    ):
        """
        Calculate foreground coverage for
        every native DINOv2 patch.
        """

        H, W = image_size
        P = self.patch_size

        if H % P != 0 or W % P != 0:
            raise ValueError(
                "Image size must be divisible "
                "by patch_size."
            )

        pixel_mask = self.boxes_to_mask(
            boxes,
            image_size
        )

        # [H, W] -> [1, 1, H, W]
        pixel_mask = pixel_mask[None, None]

        # Average value = foreground coverage
        coverage = F.avg_pool2d(
            pixel_mask,
            kernel_size=P,
            stride=P
        )

        # [1, 1, H_patch, W_patch]
        # -> [H_patch, W_patch]
        coverage = coverage[0, 0]

        return coverage

    @torch.no_grad()
    def forward(
        self,
        features,
        gt_boxes,
        image_size
    ):

        if features.ndim != 4:
            raise ValueError(
                "Expected features [B, D, H', W']."
            )

        B, D, Hp, Wp = features.shape

        H, W = image_size
        P = self.patch_size

        if len(gt_boxes) != B:
            raise ValueError(
                "GT boxes and feature batch "
                "size do not match."
            )

        if (H, W) != (Hp * P, Wp * P):
            raise ValueError(
                "Image size and native patch "
                "feature grid do not match."
            )

        if not torch.isfinite(features).all():
            raise ValueError(
                "Non-finite dense features."
            )

        device = features.device

        foreground_features = []
        background_features = []

        coverage_maps = []
        foreground_masks = []
        background_masks = []
        ambiguous_masks = []

        num_fg_candidates = 0
        num_bg_candidates = 0
        num_ambiguous = 0

        # [B, D, Hp, Wp] -> [B, Hp, Wp, D]
        spatial_features = features.permute(
            0, 2, 3, 1
        )

        for i in range(B):

            boxes = self.prepare_boxes(
                gt_boxes[i],
                image_size
            )

            # ==============================
            # 1. Original GT coverage
            # ==============================

            coverage = self.compute_patch_coverage(
                boxes,
                image_size
            )

            # ==============================
            # 2. Expanded GT coverage
            # ==============================

            expanded_boxes = self.expand_boxes(
                boxes,
                self.bg_expand_ratio
            )

            expanded_coverage = (
                self.compute_patch_coverage(
                    expanded_boxes,
                    image_size
                )
            )

            # ==============================
            # 3. Foreground mask
            # ==============================

            fg_mask = (
                coverage >= self.fg_threshold
            )

            # ==============================
            # 4. Reliable background mask
            # ==============================

            bg_mask = (
                (coverage <= self.bg_threshold) &
                (expanded_coverage == 0)
            )

            # ==============================
            # 5. Ambiguous region mask
            # ==============================

            ambiguous_mask = ~(
                fg_mask | bg_mask
            )

            num_fg_candidates += int(
                fg_mask.sum().item()
            )

            num_bg_candidates += int(
                bg_mask.sum().item()
            )

            num_ambiguous += int(
                ambiguous_mask.sum().item()
            )

            # Move masks to feature device
            fg_mask = fg_mask.to(device)
            bg_mask = bg_mask.to(device)

            ambiguous_mask = ambiguous_mask.to(
                device
            )

            # ==============================
            # 6. Extract native patch tokens
            # ==============================

            image_features = spatial_features[i]

            fg_tokens = image_features[fg_mask]
            bg_tokens = image_features[bg_mask]

            # ==============================
            # 7. Background subsampling
            # ==============================

            if self.max_bg_per_image is not None:

                if (
                    bg_tokens.shape[0]
                    > self.max_bg_per_image
                ):

                    indices = torch.randperm(
                        bg_tokens.shape[0],
                        generator=self.generator
                    )[:self.max_bg_per_image]

                    indices = indices.to(device)

                    bg_tokens = bg_tokens[indices]

            foreground_features.append(
                fg_tokens
            )

            background_features.append(
                bg_tokens
            )

            coverage_maps.append(
                coverage.to(device)
            )

            foreground_masks.append(fg_mask)
            background_masks.append(bg_mask)
            ambiguous_masks.append(
                ambiguous_mask
            )

        # ==============================
        # 8. Merge batch-level features
        # ==============================

        foreground_features = torch.cat(
            foreground_features,
            dim=0
        )

        background_features = torch.cat(
            background_features,
            dim=0
        )

        return {

            "foreground_features":
                foreground_features,

            "background_features":
                background_features,

            "coverage_maps":
                torch.stack(coverage_maps),

            "foreground_masks":
                torch.stack(foreground_masks),

            "background_masks":
                torch.stack(background_masks),

            "ambiguous_masks":
                torch.stack(ambiguous_masks),

            "statistics": {

                "num_fg_candidates":
                    num_fg_candidates,

                "num_bg_candidates":
                    num_bg_candidates,

                "num_ambiguous":
                    num_ambiguous,

                "num_fg_sampled":
                    foreground_features.shape[0],

                "num_bg_sampled":
                    background_features.shape[0],

                "num_total_patches":
                    B * Hp * Wp
            }
        }