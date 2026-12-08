
import os

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


BANK_PATH = "output/rgb_prototype_bank.pt"

SAVE_DIR = "output/prototype_analysis"


def main():

    os.makedirs(SAVE_DIR, exist_ok=True)

    # ==========================================
    # 1. Load prototype bank
    # ==========================================

    bank = torch.load(
        BANK_PATH,
        map_location="cpu"
    )

    fg = bank["foreground"].float()
    bg = bank["background"].float()

    fg_counts = bank[
        "foreground_cluster_counts"
    ]

    bg_counts = bank[
        "background_cluster_counts"
    ]

    stats = bank["sampling_statistics"]
    metadata = bank["metadata"]

    # ==========================================
    # 2. Basic information
    # ==========================================

    print("=" * 60)
    print("RGB Multi-Prototype Bank Inspection")
    print("=" * 60)

    print("\n[1] Prototype Shapes")

    print("FG shape:", fg.shape)
    print("BG shape:", bg.shape)

    print("\n[2] Prototype Norms")

    fg_norms = fg.norm(dim=1)
    bg_norms = bg.norm(dim=1)

    print("FG norms:", fg_norms.tolist())
    print("BG norms:", bg_norms.tolist())

    assert fg.ndim == 2
    assert bg.ndim == 2

    assert fg.shape[1] == bg.shape[1]
    assert fg.shape[1] == 384

    assert torch.isfinite(fg).all()
    assert torch.isfinite(bg).all()

    assert torch.allclose(
        fg_norms,
        torch.ones_like(fg_norms),
        atol=1e-4,
        rtol=0
    )

    assert torch.allclose(
        bg_norms,
        torch.ones_like(bg_norms),
        atol=1e-4,
        rtol=0
    )

    # ==========================================
    # 3. Sampling statistics
    # ==========================================

    print("\n[3] Sampling Statistics")

    for key, value in stats.items():
        print(f"{key}: {value}")

    num_images_with_gt = stats[
        "num_images_with_gt"
    ]

    num_images_without_fg = stats[
        "num_images_without_fg"
    ]

    if num_images_with_gt > 0:

        missing_fg_ratio = (
            num_images_without_fg
            / num_images_with_gt
        )

        print(
            "Images with GT but no FG tokens: "
            f"{missing_fg_ratio * 100:.4f}%"
        )

    # ==========================================
    # 4. Cluster distribution
    # ==========================================

    print("\n[4] Cluster Distribution")

    assert fg_counts.numel() == fg.shape[0]
    assert bg_counts.numel() == bg.shape[0]

    assert (fg_counts > 0).all()
    assert (bg_counts > 0).all()

    assert fg_counts.sum().item() == (
        stats["num_fg_retained"]
    )

    assert bg_counts.sum().item() == (
        stats["num_bg_retained"]
    )

    fg_ratios = (
        fg_counts.float()
        / fg_counts.sum()
    )

    bg_ratios = (
        bg_counts.float()
        / bg_counts.sum()
    )

    print("\nForeground clusters:")

    for i, (count, ratio) in enumerate(
        zip(fg_counts, fg_ratios)
    ):

        print(
            f"FG-{i + 1}: "
            f"{count.item()} tokens, "
            f"{ratio.item() * 100:.2f}%"
        )

    print("\nBackground clusters:")

    for i, (count, ratio) in enumerate(
        zip(bg_counts, bg_ratios)
    ):

        print(
            f"BG-{i + 1}: "
            f"{count.item()} tokens, "
            f"{ratio.item() * 100:.2f}%"
        )

    # ==========================================
    # 5. Cosine similarity
    # ==========================================

    fg = F.normalize(fg, dim=1)
    bg = F.normalize(bg, dim=1)

    sim_ff = fg @ fg.T
    sim_bb = bg @ bg.T
    sim_fb = fg @ bg.T

    def off_diagonal_mean(matrix):

        if matrix.shape[0] <= 1:
            return float("nan")

        mask = ~torch.eye(
            matrix.shape[0],
            dtype=torch.bool
        )

        return matrix[mask].mean().item()

    print("\n[5] Prototype Similarity")

    print(
        "FG-FG mean cosine:",
        off_diagonal_mean(sim_ff)
    )

    print(
        "BG-BG mean cosine:",
        off_diagonal_mean(sim_bb)
    )

    print(
        "FG-BG mean cosine:",
        sim_fb.mean().item()
    )

    print(
        "FG-BG max cosine:",
        sim_fb.max().item()
    )

    print(
        "FG-BG min cosine:",
        sim_fb.min().item()
    )

    # ==========================================
    # 6. Plot cluster distribution
    # ==========================================

    def plot_distribution(
        counts,
        prefix,
        title,
        filename,
        color
    ):

        labels = [
            f"{prefix}{i + 1}"
            for i in range(len(counts))
        ]

        plt.figure(figsize=(7, 4))

        bars = plt.bar(
            labels,
            counts.numpy(),
            color=color
        )

        plt.bar_label(
            bars,
            padding=3,
            fontsize=9
        )

        plt.title(title)
        plt.xlabel("Prototype")
        plt.ylabel("Number of Tokens")

        plt.margins(y=0.15)
        plt.tight_layout()

        plt.savefig(
            os.path.join(SAVE_DIR, filename),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

    plot_distribution(
        fg_counts,
        "F",
        "Foreground Prototype Distribution",
        "foreground_distribution.png",
        "#527FA8"
    )

    plot_distribution(
        bg_counts,
        "B",
        "Background Prototype Distribution",
        "background_distribution.png",
        "#BC9165"
    )

    # ==========================================
    # 7. Plot cosine similarity heatmaps
    # ==========================================

    def plot_similarity(
        matrix,
        row_prefix,
        col_prefix,
        title,
        filename
    ):

        fig, ax = plt.subplots(
            figsize=(6, 5)
        )

        im = ax.imshow(
            matrix.numpy(),
            cmap="coolwarm",
            vmin=-1,
            vmax=1
        )

        ax.set_xticks(
            range(matrix.shape[1])
        )

        ax.set_yticks(
            range(matrix.shape[0])
        )

        ax.set_xticklabels([
            f"{col_prefix}{i + 1}"
            for i in range(matrix.shape[1])
        ])

        ax.set_yticklabels([
            f"{row_prefix}{i + 1}"
            for i in range(matrix.shape[0])
        ])

        for i in range(matrix.shape[0]):

            for j in range(matrix.shape[1]):

                value = matrix[i, j].item()

                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=(
                        "white"
                        if abs(value) > 0.7
                        else "black"
                    )
                )

        fig.colorbar(
            im,
            ax=ax,
            label="Cosine Similarity"
        )

        ax.set_title(title)

        fig.tight_layout()

        fig.savefig(
            os.path.join(SAVE_DIR, filename),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    plot_similarity(
        sim_ff,
        "F",
        "F",
        "Foreground-Foreground Similarity",
        "fg_fg_similarity.png"
    )

    plot_similarity(
        sim_bb,
        "B",
        "B",
        "Background-Background Similarity",
        "bg_bg_similarity.png"
    )

    plot_similarity(
        sim_fb,
        "F",
        "B",
        "Foreground-Background Similarity",
        "fg_bg_similarity.png"
    )

    # ==========================================
    # 8. Metadata
    # ==========================================

    print("\n[6] Metadata")

    for key, value in metadata.items():
        print(f"{key}: {value}")

    print("\n" + "=" * 60)

    print("Prototype Bank Inspection Finished")

    print("Figures saved to:", SAVE_DIR)

    print("=" * 60)


if __name__ == "__main__":
    main()