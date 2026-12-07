
import torch
import torch.nn.functional as F


@torch.no_grad()
def spherical_kmeans(
    features,
    num_clusters=8,
    max_iters=100,
    tol=1e-4,
    chunk_size=16384,
    seed=42,
    eps=1e-6,
    verbose=True
):
    """
    Spherical K-means clustering.

    Args:
        features:
            Tensor [N, D].

        num_clusters:
            Number of semantic prototypes.

        max_iters:
            Maximum clustering iterations.

        tol:
            Convergence threshold.

        chunk_size:
            Number of features processed
            per similarity computation.

        seed:
            Random initialization seed.

        eps:
            Numerical stability constant.

        verbose:
            Whether to print clustering logs.

    Returns:
        prototypes:
            Tensor [K, D], L2-normalized.

        assignments:
            Tensor [N], cluster indices.

        cluster_counts:
            Tensor [K], number of samples
            assigned to each cluster.
    """

    # ==========================================
    # 1. Input validation
    # ==========================================

    if features.ndim != 2:
        raise ValueError(
            "Expected features with shape [N, D]."
        )

    N, D = features.shape

    if N == 0 or D == 0:
        raise ValueError("Empty feature tensor.")

    if not 1 <= num_clusters <= N:
        raise ValueError(
            f"Invalid number of clusters: "
            f"{num_clusters}, N={N}."
        )

    if max_iters < 1:
        raise ValueError(
            "max_iters must be positive."
        )

    if chunk_size < 1:
        raise ValueError(
            "chunk_size must be positive."
        )

    if tol < 0 or eps <= 0:
        raise ValueError(
            "Invalid tol or eps."
        )

    features = features.detach().float()

    device = features.device

    if not torch.isfinite(features).all():
        raise ValueError(
            "Non-finite input features."
        )

    feature_norms = features.norm(
        p=2,
        dim=1
    )

    if (feature_norms <= eps).any():
        raise ValueError(
            "Zero or near-zero feature norm."
        )

    # Disable AMP for stable cosine clustering
    with torch.autocast(
        device_type=device.type,
        enabled=False
    ):

        # ======================================
        # 2. L2 normalization
        # ======================================

        features = F.normalize(
            features,
            p=2,
            dim=1,
            eps=eps
        )

        # ======================================
        # 3. Initialize prototypes
        # ======================================

        generator = torch.Generator(
            device=device
        )

        generator.manual_seed(seed)

        init_indices = torch.randperm(
            N,
            generator=generator,
            device=device
        )[:num_clusters]

        prototypes = features[
            init_indices
        ].clone()

        # ======================================
        # 4. Chunked cosine assignment
        # ======================================

        def assign_clusters(centers):

            all_assignments = []
            all_scores = []

            for start in range(
                0, N, chunk_size
            ):

                end = min(
                    start + chunk_size,
                    N
                )

                chunk = features[start:end]

                # [Nc, D] @ [D, K]
                # -> [Nc, K]

                similarity = (
                    chunk @ centers.T
                )

                scores, assignments = (
                    similarity.max(dim=1)
                )

                all_assignments.append(
                    assignments
                )

                all_scores.append(scores)

            return (
                torch.cat(all_assignments),
                torch.cat(all_scores)
            )

        if verbose:

            print("=" * 60)
            print("Spherical K-means")
            print("=" * 60)

            print("Number of features:", N)
            print("Feature dimension:", D)
            print("Number of clusters:", num_clusters)
            print("Device:", device)

        converged = False

        # ======================================
        # 5. Iterative clustering
        # ======================================

        for iteration in range(max_iters):

            # Step A: Assign each feature

            assignments, best_scores = (
                assign_clusters(prototypes)
            )

            cluster_counts = torch.bincount(
                assignments,
                minlength=num_clusters
            )

            # Step B: Accumulate features

            new_prototypes = torch.zeros(
                num_clusters,
                D,
                device=device,
                dtype=torch.float32
            )

            new_prototypes.index_add_(
                0,
                assignments,
                features
            )

            # Step C: Detect invalid clusters

            center_norms = (
                new_prototypes.norm(dim=1)
            )

            invalid_clusters = (
                (cluster_counts == 0) |
                (center_norms <= eps)
            )

            has_invalid = bool(
                invalid_clusters.any().item()
            )

            # Step D: Reinitialize empty
            # or degenerate clusters

            if has_invalid:

                num_invalid = int(
                    invalid_clusters.sum().item()
                )

                # Select poorly represented
                # features as new centers.

                hard_indices = torch.topk(
                    best_scores,
                    k=num_invalid,
                    largest=False
                ).indices

                new_prototypes[
                    invalid_clusters
                ] = features[hard_indices]

            # Step E: Project cluster centers
            # back onto the unit sphere

            new_prototypes = F.normalize(
                new_prototypes,
                p=2,
                dim=1,
                eps=eps
            )

            # Step F: Calculate center shift

            center_shift = (
                new_prototypes - prototypes
            ).norm(dim=1).max().item()

            prototypes = new_prototypes

            if verbose:

                print(
                    f"Iter {iteration + 1:03d} | "
                    f"Shift: {center_shift:.6f} | "
                    f"Mean cosine (before update): "
                    f"{best_scores.mean().item():.6f} | "
                    f"Invalid clusters: "
                    f"{int(invalid_clusters.sum().item())}"
                )

            # Do not stop immediately after
            # reinitializing invalid clusters.

            if (
                center_shift < tol
                and not has_invalid
            ):

                converged = True

                if verbose:
                    print(
                        f"Converged at iteration "
                        f"{iteration + 1}."
                    )

                break

        # ======================================
        # 6. Recompute final assignments
        # ======================================

        assignments, final_scores = (
            assign_clusters(prototypes)
        )

        cluster_counts = torch.bincount(
            assignments,
            minlength=num_clusters
        )

        # ======================================
        # 7. Final validation
        # ======================================

        if (cluster_counts == 0).any():

            raise RuntimeError(
                "Empty clusters remain. "
                "Try fewer clusters or "
                "another random seed."
            )

        if not torch.isfinite(prototypes).all():

            raise RuntimeError(
                "Non-finite prototypes."
            )

        prototype_norms = prototypes.norm(
            p=2,
            dim=1
        )

        if not torch.allclose(
            prototype_norms,
            torch.ones_like(prototype_norms),
            atol=1e-4,
            rtol=0
        ):

            raise RuntimeError(
                "Prototypes are not "
                "L2-normalized."
            )

        if verbose:

            print("=" * 60)

            print("Clustering finished.")
            print("Converged:", converged)

            print(
                "Prototype shape:",
                prototypes.shape
            )

            print(
                "Cluster counts:",
                cluster_counts.cpu().tolist()
            )

            print(
                "Prototype norms:",
                prototype_norms.cpu().tolist()
            )

            print(
                "Final mean cosine:",
                final_scores.mean().item()
            )

            print("=" * 60)

    return (
        prototypes,
        assignments,
        cluster_counts
    )