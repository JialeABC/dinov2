
import torch
import torch.nn as nn


class DenseFeatureExtractor(nn.Module):
    """
    Extract spatial patch features from DINOv2.

    Input:
        images: [B, C, H, W]

    Output:
        features: [B, D, H_patch, W_patch]
    """

    def __init__(self, backbone, patch_size=None):
        super().__init__()

        self.backbone = backbone

        if patch_size is None:
            patch_size = getattr(
                backbone, "patch_size", 14
            )

        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size)

        self.patch_size = tuple(patch_size)

    def forward(self, images):

        B, C, H, W = images.shape

        patch_h, patch_w = self.patch_size

        if H % patch_h != 0 or W % patch_w != 0:
            raise ValueError(
                f"Input size {(H, W)} must be divisible "
                f"by patch size {self.patch_size}."
            )

        H_patch = H // patch_h
        W_patch = W // patch_w

        # Extract DINOv2 features
        outputs = self.backbone.forward_features(images)

        # Exclude CLS and register tokens
        patch_tokens = outputs["x_norm_patchtokens"]

        # [B, N, D]
        B_token, N, D = patch_tokens.shape

        expected_tokens = H_patch * W_patch

        if B_token != B or N != expected_tokens:
            raise ValueError(
                f"Unexpected token shape: "
                f"{patch_tokens.shape}. "
                f"Expected {expected_tokens} patch tokens."
            )

        # [B, N, D] -> [B, H', W', D]
        features = patch_tokens.reshape(
            B, H_patch, W_patch, D
        )

        # [B, H', W', D] -> [B, D, H', W']
        features = features.permute(
            0, 3, 1, 2
        ).contiguous()

        return features



class RGBDenseFeatureExtractor(nn.Module):
    """
    RGB Adapter -> AGME -> Frozen DINOv2
    """

    def __init__(
        self,
        rgb_adapter,
        agme,
        backbone,
        patch_size=None
    ):
        super().__init__()

        self.rgb_adapter = rgb_adapter
        self.agme = agme

        self.dense_extractor = DenseFeatureExtractor(
            backbone=backbone,
            patch_size=patch_size
        )

        # Offline prototype construction:
        # freeze all existing parameters.
        self.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def forward(self, images):

        # Step 1: RGB modality adaptation
        x = self.rgb_adapter(images)

        # Step 2: Shared gating
        x = self.agme(x)

        # Step 3: Dense spatial feature extraction
        features = self.dense_extractor(x)

        return features