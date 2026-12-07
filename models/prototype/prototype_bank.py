
import os

import torch
import torch.nn.functional as F

from .region_sampler import (
    ForegroundBackgroundRegionSampler
)

from .spherical_kmeans import spherical_kmeans


# ==============================================
# 1. Reservoir Feature Pool
# ==============================================

class ReservoirFeaturePool:
    """
    Memory-bounded global feature pool.

    Each candidate feature receives an independent
    random priority. Only the highest-priority
    features are retained.
    """

    def __init__(
        self,
        capacity=200000,
        seed=42
    ):

        if capacity < 1:
            raise ValueError(
                "capacity must be positive."
            )

        self.capacity = capacity

        self.features = None
        self.priorities = None

        self.total_seen = 0

        self.generator = torch.Generator(
            device="cpu"
        )

        self.generator.manual_seed(seed)

    @torch.no_grad()
    def add(self, features):

        if features.ndim != 2:
            raise ValueError(
                "Expected features [N, D]."
            )

        if features.shape[0] == 0:
            return

        features = features.detach().to(
            device="cpu",
            dtype=torch.float32
        )

        if not torch.isfinite(features).all():
            raise ValueError(
                "Non-finite feature detected."
            )

        N = features.shape[0]

        self.total_seen += N

        priorities = torch.rand(
            N,
            generator=self.generator,
            dtype=torch.float64
        )

        # First batch

        if self.features is None:

            self.features = features
            self.priorities = priorities

        else:

            if (
                features.shape[1]
                != self.features.shape[1]
            ):
                raise ValueError(
                    "Feature dimension mismatch."
                )

            # Fast rejection when pool is full

            if (
                self.features.shape[0]
                == self.capacity
            ):

                threshold = (
                    self.priorities.min()
                )

                keep = priorities > threshold

                features = features[keep]
                priorities = priorities[keep]

                if features.shape[0] == 0:
                    return

            self.features = torch.cat(
                [
                    self.features,
                    features
                ],
                dim=0
            )

            self.priorities = torch.cat(
                [
                    self.priorities,
                    priorities
                ],
                dim=0
            )

        # Keep only top-priority samples

        if (
            self.features.shape[0]
            > self.capacity
        ):

            indices = torch.topk(
                self.priorities,
                k=self.capacity,
                largest=True,
                sorted=False
            ).indices

            self.features = (
                self.features[indices]
            )

            self.priorities = (
                self.priorities[indices]
            )

    def get_features(self):

        if self.features is None:
            raise RuntimeError(
                "Feature pool is empty."
            )

        return self.features

    def __len__(self):

        if self.features is None:
            return 0

        return self.features.shape[0]


# ==============================================
# 2. Collect RGB Features
# ==============================================

@torch.no_grad()
def collect_rgb_features(
    model,
    data_loader,
    device,
    layer_idx=-1,
    patch_size=14,
    fg_threshold=0.3,
    bg_threshold=0.0,
    bg_expand_ratio=1.2,
    max_bg_per_image=64,
    max_fg_features=200000,
    max_bg_features=200000,
    seed=42,
    log_interval=100
):
    """
    Collect foreground and background patch
    features from the RGB training dataset.
    """

    if log_interval < 1:
        raise ValueError(
            "log_interval must be positive."
        )

    sampler = ForegroundBackgroundRegionSampler(
        patch_size=patch_size,
        fg_threshold=fg_threshold,
        bg_threshold=bg_threshold,
        bg_expand_ratio=bg_expand_ratio,
        max_bg_per_image=max_bg_per_image,
        seed=seed
    )

    fg_pool = ReservoirFeaturePool(
        capacity=max_fg_features,
        seed=seed
    )

    bg_pool = ReservoirFeaturePool(
        capacity=max_bg_features,
        seed=seed + 1
    )

    statistics = {

        "num_images": 0,

        "num_total_patches": 0,

        "num_fg_candidates": 0,

        "num_bg_candidates": 0,

        "num_ambiguous": 0,

        "num_fg_sampled": 0,

        "num_bg_sampled": 0,

        "num_images_with_gt": 0,

        "num_images_without_fg": 0,

        "num_gt_boxes": 0
    }

    was_training = model.training

    model.eval()

    print("=" * 60)
    print("Collecting RGB Patch Features")
    print("=" * 60)

    try:

        for batch_idx, data in enumerate(
            data_loader
        ):

            # ==================================
            # A. Load RGB images and GT boxes
            # ==================================

            images = data["img"].to(
                device,
                non_blocking=True
            )

            data_samples = data[
                "data_samples"
            ]

            gt_boxes = []

            for sample in data_samples:

                boxes = (
                    sample.gt_instances.bboxes
                )

                # Support MMDetection BaseBoxes
                if hasattr(boxes, "tensor"):
                    boxes = boxes.tensor

                gt_boxes.append(boxes)

                statistics["num_gt_boxes"] += (
                    boxes.shape[0]
                )

                if boxes.shape[0] > 0:

                    statistics[
                        "num_images_with_gt"
                    ] += 1

            H, W = images.shape[-2:]

            # ==================================
            # B. Extract dense RGB features
            # ==================================

            dense_features = model(
                images,
                mode="dense_features",
                modality="rgb",
                layer_idx=layer_idx,
                normalize=False
            )

            # ==================================
            # C. Foreground-background sampling
            # ==================================

            result = sampler(
                features=dense_features,
                gt_boxes=gt_boxes,
                image_size=(H, W)
            )

            fg_features = result[
                "foreground_features"
            ]

            bg_features = result[
                "background_features"
            ]

            # ==================================
            # D. Update global feature pools
            # ==================================

            fg_pool.add(fg_features)
            bg_pool.add(bg_features)

            # ==================================
            # E. Update statistics
            # ==================================

            statistics["num_images"] += (
                images.shape[0]
            )

            for key, value in (
                result["statistics"].items()
            ):

                statistics[key] += int(value)

            fg_masks = result[
                "foreground_masks"
            ]

            for i, boxes in enumerate(
                gt_boxes
            ):

                if boxes.shape[0] > 0:

                    if not fg_masks[i].any():

                        statistics[
                            "num_images_without_fg"
                        ] += 1

            # ==================================
            # F. Print progress
            # ==================================

            if (
                (batch_idx + 1) % log_interval == 0
                or batch_idx == 0
            ):

                print(
                    f"Batch "
                    f"[{batch_idx + 1}/"
                    f"{len(data_loader)}] | "
                    f"Images: "
                    f"{statistics['num_images']} | "
                    f"FG pool: {len(fg_pool)} | "
                    f"BG pool: {len(bg_pool)}"
                )

    finally:

        model.train(was_training)

    # ==========================================
    # G. Retrieve final feature pools
    # ==========================================

    foreground_features = (
        fg_pool.get_features()
    )

    background_features = (
        bg_pool.get_features()
    )

    statistics["num_fg_retained"] = (
        len(fg_pool)
    )

    statistics["num_bg_retained"] = (
        len(bg_pool)
    )

    statistics["num_fg_seen"] = (
        fg_pool.total_seen
    )

    statistics["num_bg_seen"] = (
        bg_pool.total_seen
    )

    print("=" * 60)
    print("RGB Feature Collection Finished")
    print("=" * 60)

    print(
        "Foreground feature pool:",
        foreground_features.shape
    )

    print(
        "Background feature pool:",
        background_features.shape
    )

    for key, value in statistics.items():

        print(f"{key}: {value}")

    return (
        foreground_features,
        background_features,
        statistics
    )


# ==============================================
# 3. Prototype Quality Statistics
# ==============================================

@torch.no_grad()
def compute_prototype_statistics(
    fg_prototypes,
    bg_prototypes
):

    fg_prototypes = F.normalize(
        fg_prototypes.float(),
        dim=1
    )

    bg_prototypes = F.normalize(
        bg_prototypes.float(),
        dim=1
    )

    # Within-bank cosine similarity

    fg_similarity = (
        fg_prototypes @ fg_prototypes.T
    )

    bg_similarity = (
        bg_prototypes @ bg_prototypes.T
    )

    # Cross-bank cosine similarity

    cross_similarity = (
        fg_prototypes @ bg_prototypes.T
    )

    def off_diagonal_mean(matrix):

        K = matrix.shape[0]

        if K <= 1:
            return None

        mask = ~torch.eye(
            K,
            dtype=torch.bool,
            device=matrix.device
        )

        return matrix[mask].mean().item()

    return {

        "fg_mean_pairwise_cosine":
            off_diagonal_mean(
                fg_similarity
            ),

        "bg_mean_pairwise_cosine":
            off_diagonal_mean(
                bg_similarity
            ),

        "fg_bg_mean_cosine":
            cross_similarity.mean().item(),

        "fg_bg_max_cosine":
            cross_similarity.max().item(),

        "fg_similarity_matrix":
            fg_similarity.cpu(),

        "bg_similarity_matrix":
            bg_similarity.cpu(),

        "fg_bg_similarity_matrix":
            cross_similarity.cpu()
    }


# ==============================================
# 4. Build RGB Multi-Prototype Bank
# ==============================================

@torch.no_grad()
def build_rgb_prototype_bank(
    model,
    data_loader,
    device,
    save_path="rgb_prototype_bank.pt",
    layer_idx=-1,
    patch_size=14,
    fg_threshold=0.3,
    bg_threshold=0.0,
    bg_expand_ratio=1.2,
    max_bg_per_image=64,
    max_fg_features=200000,
    max_bg_features=200000,
    num_fg_prototypes=8,
    num_bg_prototypes=8,
    max_iters=100,
    tol=1e-4,
    chunk_size=16384,
    seed=42,
    cluster_device=None,
    metadata=None
):

    # ==========================================
    # A. Collect RGB feature pools
    # ==========================================

    (
        foreground_features,
        background_features,
        statistics
    ) = collect_rgb_features(

        model=model,

        data_loader=data_loader,

        device=device,

        layer_idx=layer_idx,

        patch_size=patch_size,

        fg_threshold=fg_threshold,

        bg_threshold=bg_threshold,

        bg_expand_ratio=bg_expand_ratio,

        max_bg_per_image=max_bg_per_image,

        max_fg_features=max_fg_features,

        max_bg_features=max_bg_features,

        seed=seed
    )

    if (
        foreground_features.shape[0]
        < num_fg_prototypes
    ):
        raise RuntimeError(
            "Insufficient foreground features."
        )

    if (
        background_features.shape[0]
        < num_bg_prototypes
    ):
        raise RuntimeError(
            "Insufficient background features."
        )

    if (
        foreground_features.shape[1]
        != background_features.shape[1]
    ):
        raise RuntimeError(
            "FG/BG feature dimension mismatch."
        )

    if cluster_device is None:

        cluster_device = device

    # ==========================================
    # B. Foreground spherical clustering
    # ==========================================

    print("\nBuilding foreground prototypes...")

    fg_prototypes, _, fg_counts = (
        spherical_kmeans(

            features=foreground_features.to(
                cluster_device
            ),

            num_clusters=num_fg_prototypes,

            max_iters=max_iters,

            tol=tol,

            chunk_size=chunk_size,

            seed=seed
        )
    )

    fg_prototypes = fg_prototypes.cpu()
    fg_counts = fg_counts.cpu()

    # ==========================================
    # C. Background spherical clustering
    # ==========================================

    print("\nBuilding background prototypes...")

    bg_prototypes, _, bg_counts = (
        spherical_kmeans(

            features=background_features.to(
                cluster_device
            ),

            num_clusters=num_bg_prototypes,

            max_iters=max_iters,

            tol=tol,

            chunk_size=chunk_size,

            seed=seed
        )
    )

    bg_prototypes = bg_prototypes.cpu()
    bg_counts = bg_counts.cpu()

    # ==========================================
    # D. Prototype quality statistics
    # ==========================================

    quality = compute_prototype_statistics(
        fg_prototypes,
        bg_prototypes
    )

    # ==========================================
    # E. Assemble knowledge bank
    # ==========================================

    prototype_bank = {

        "foreground":
            fg_prototypes,

        "background":
            bg_prototypes,

        "foreground_cluster_counts":
            fg_counts,

        "background_cluster_counts":
            bg_counts,

        "sampling_statistics":
            statistics,

        "quality_statistics":
            quality,

        "metadata": {

            **(metadata or {}),

            "format_version": 1,

            "module": "MPCSM",

            "modality": "rgb",

            "feature_dim":
                fg_prototypes.shape[1],

            "layer_idx": layer_idx,

            "patch_size": patch_size,

            "fg_threshold": fg_threshold,

            "bg_threshold": bg_threshold,

            "bg_expand_ratio":
                bg_expand_ratio,

            "max_bg_per_image":
                max_bg_per_image,

            "max_fg_features":
                max_fg_features,

            "max_bg_features":
                max_bg_features,

            "num_fg_prototypes":
                num_fg_prototypes,

            "num_bg_prototypes":
                num_bg_prototypes,

            "clustering":
                "spherical_kmeans",

            "feature_pool_sampling":
                "random_priority_reservoir",

            "max_iters": max_iters,

            "tol": tol,

            "chunk_size": chunk_size,

            "seed": seed
        }
    }

    # ==========================================
    # F. Save knowledge bank
    # ==========================================

    save_dir = os.path.dirname(save_path)

    if save_dir:

        os.makedirs(
            save_dir,
            exist_ok=True
        )

    torch.save(
        prototype_bank,
        save_path
    )

    print("=" * 60)
    print("RGB Multi-Prototype Bank Completed")
    print("=" * 60)

    print(
        "FG prototypes:",
        fg_prototypes.shape
    )

    print(
        "BG prototypes:",
        bg_prototypes.shape
    )

    print(
        "FG cluster counts:",
        fg_counts.tolist()
    )

    print(
        "BG cluster counts:",
        bg_counts.tolist()
    )

    print(
        "FG pairwise cosine:",
        quality["fg_mean_pairwise_cosine"]
    )

    print(
        "BG pairwise cosine:",
        quality["bg_mean_pairwise_cosine"]
    )

    print(
        "FG-BG mean cosine:",
        quality["fg_bg_mean_cosine"]
    )

    print(
        "FG-BG maximum cosine:",
        quality["fg_bg_max_cosine"]
    )

    print("Saved to:", save_path)

    return prototype_bank