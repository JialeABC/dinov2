
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


IMG_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}


def load_map(data, key):

    value = data[key].detach().float().cpu()

    if value.ndim == 3 and value.shape[0] == 1:
        value = value.squeeze(0)

    if value.ndim != 2:
        raise ValueError(
            f"Invalid shape for {key}: {value.shape}"
        )

    if not torch.isfinite(value).all():
        raise ValueError(f"Non-finite map: {key}")

    return value.numpy()


def resolve_image_path(
    data,
    image_paths,
    allow_index_mapping=False,
):

    # Prefer original image metadata
    for key in ("img_path", "image_path", "image_name"):

        if key not in data or data[key] is None:
            continue

        saved_path = Path(str(data[key]))

        matches = [
            path for path in image_paths
            if path.name == saved_path.name
        ]

        if len(matches) == 1:

            image_path = matches[0]

            if "dataset_index" in data:

                index = int(data["dataset_index"])

                if not 0 <= index < len(image_paths):
                    raise IndexError(index)

                if image_paths[index] != image_path:
                    raise RuntimeError(
                        "Image path and dataset index mismatch."
                    )

            return image_path, key

        raise RuntimeError(
            f"Cannot uniquely resolve image: {saved_path}"
        )

    # Fall back to the original dataset index
    if not allow_index_mapping:
        raise RuntimeError(
            "No image path metadata. "
            "Verify the original training dataset and "
            "enable --allow-index-mapping."
        )

    if "dataset_index" not in data:
        raise KeyError(
            "Neither image path nor dataset_index found."
        )

    index = int(data["dataset_index"])

    if not 0 <= index < len(image_paths):
        raise IndexError(
            f"Invalid dataset index: {index}"
        )

    return image_paths[index], "dataset_index"


def load_ir_image(image_path, img_size):

    image = cv2.imdecode(
        np.fromfile(
            str(image_path),
            dtype=np.uint8,
        ),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise RuntimeError(
            f"Failed to read: {image_path}"
        )

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB,
    )

    image = cv2.resize(
        image,
        (img_size, img_size),
        interpolation=cv2.INTER_LINEAR,
    )

    return image.astype(np.float32) / 255.0


def resize_map(value, img_size, nearest=False):

    interpolation = (
        cv2.INTER_NEAREST
        if nearest
        else cv2.INTER_LINEAR
    )

    return cv2.resize(
        value.astype(np.float32),
        (img_size, img_size),
        interpolation=interpolation,
    )


def save_visualization(
    image,
    data,
    image_path,
    save_path,
    img_size=672,
    alpha=0.45,
):

    # ==========================================
    # 1. Read CSRM results
    # ==========================================

    response = load_map(data, "vehicle_response")

    fg_mask = load_map(data, "fg_mask") > 0.5
    bg_mask = load_map(data, "bg_mask") > 0.5
    uncertain_mask = (
        load_map(data, "uncertain_mask") > 0.5
    )

    for mask in (fg_mask, bg_mask, uncertain_mask):

        if mask.shape != response.shape:
            raise ValueError("Map shape mismatch.")

    if np.any(fg_mask & bg_mask):
        raise RuntimeError("FG/BG masks overlap.")

    if not np.array_equal(
        uncertain_mask,
        ~(fg_mask | bg_mask),
    ):
        raise RuntimeError("Invalid uncertain mask.")

    fg_ratio = float(fg_mask.mean())
    bg_ratio = float(bg_mask.mean())
    unc_ratio = float(uncertain_mask.mean())

    # ==========================================
    # 2. Resize patch maps
    # ==========================================

    response_up = resize_map(
        response,
        img_size,
        nearest=False,
    )

    response_up = np.clip(
        response_up, 0.0, 1.0
    )

    fg_up = resize_map(
        fg_mask, img_size, nearest=True
    ) > 0.5

    bg_up = resize_map(
        bg_mask, img_size, nearest=True
    ) > 0.5

    # ==========================================
    # 3. Vehicle semantic response overlay
    # ==========================================

    heatmap = plt.get_cmap("jet")(
        response_up
    )[:, :, :3]

    response_overlay = (
        (1.0 - alpha) * image
        + alpha * heatmap
    )

    # ==========================================
    # 4. Reliable foreground overlay
    # ==========================================

    fg_color = np.array(
        [0.10, 0.90, 0.25],
        dtype=np.float32,
    )

    bg_color = np.array(
        [0.15, 0.50, 1.00],
        dtype=np.float32,
    )

    fg_overlay = image.copy()

    fg_overlay[fg_up] = (
        (1.0 - alpha) * image[fg_up]
        + alpha * fg_color
    )

    # ==========================================
    # 5. Semantic region mining overlay
    # ==========================================

    mining_overlay = image.copy()

    mining_overlay[fg_up] = (
        (1.0 - alpha) * image[fg_up]
        + alpha * fg_color
    )

    mining_overlay[bg_up] = (
        (1.0 - alpha) * image[bg_up]
        + alpha * bg_color
    )

    # Uncertain regions retain the original image.

    # ==========================================
    # 6. Visualization
    # ==========================================

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 13),
        constrained_layout=True,
    )

    axes[0, 0].imshow(image)
    axes[0, 0].set_title(
        "Original IR Image",
        fontsize=14,
    )

    axes[0, 1].imshow(response_overlay)
    axes[0, 1].set_title(
        "Vehicle Semantic Response Overlay",
        fontsize=14,
    )

    sm = plt.cm.ScalarMappable(
        cmap="jet",
        norm=plt.Normalize(0, 1),
    )

    fig.colorbar(
        sm,
        ax=axes[0, 1],
        fraction=0.046,
        pad=0.04,
    )

    axes[1, 0].imshow(fg_overlay)
    axes[1, 0].set_title(
        f"Reliable Foreground Overlay "
        f"({fg_ratio:.2%})",
        fontsize=14,
    )

    axes[1, 1].imshow(mining_overlay)
    axes[1, 1].set_title(
        "CSRM Semantic Mining Overlay",
        fontsize=14,
    )

    legend_elements = [
        Patch(
            facecolor=fg_color,
            label="Reliable FG",
        ),
        Patch(
            facecolor=bg_color,
            label="Reliable BG",
        ),
        Patch(
            facecolor="gray",
            label="Uncertain (unchanged)",
        ),
    ]

    axes[1, 1].legend(
        handles=legend_elements,
        loc="lower right",
        fontsize=10,
    )

    for ax in axes.flat:
        ax.axis("off")

    fig.suptitle(
        f"{save_path.stem}\n"
        f"{image_path.name}\n"
        f"FG={fg_ratio:.2%} | "
        f"BG={bg_ratio:.2%} | "
        f"UNC={unc_ratio:.2%}",
        fontsize=14,
    )

    fig.savefig(
        save_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    return {
        "fg_ratio": fg_ratio,
        "bg_ratio": bg_ratio,
        "uncertain_ratio": unc_ratio,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ir-root",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--response-dir",
        default=(
            "output/csrm_dual_threshold_similarity/"
            "response_maps"
        ),
    )

    parser.add_argument(
        "--output-dir",
        default="output/csrm_aligned_visualizations",
    )

    parser.add_argument(
        "--max-images",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--img-size",
        type=int,
        default=672,
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.45,
    )

    parser.add_argument(
        "--allow-index-mapping",
        action="store_true",
    )

    args = parser.parse_args()

    if args.max_images <= 0 or args.img_size <= 0:
        raise ValueError("Invalid image count or size.")

    if not 0 <= args.alpha <= 1:
        raise ValueError("Alpha must be in [0, 1].")

    # ==========================================
    # 1. Reproduce original training dataset order
    # ==========================================

    image_dir = (
        Path(args.ir_root) / "images" / "train"
    )

    if not image_dir.is_dir():
        raise FileNotFoundError(image_dir)

    image_paths = sorted([
        path
        for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in IMG_EXTENSIONS
    ])

    response_dir = Path(args.response_dir)
    output_dir = Path(args.output_dir)

    pt_files = sorted(
        response_dir.glob("*.pt")
    )[:args.max_images]

    if not image_paths:
        raise RuntimeError("No IR images found.")

    if not pt_files:
        raise RuntimeError("No response maps found.")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(f"IR training images: {len(image_paths)}")
    print(f"Response maps: {len(pt_files)}")

    image_mapping = []

    # ==========================================
    # 2. Generate aligned visualizations
    # ==========================================

    for pt_path in pt_files:

        data = torch.load(
            pt_path,
            map_location="cpu",
            weights_only=True,
        )

        image_path, mapping_method = (
            resolve_image_path(
                data,
                image_paths,
                args.allow_index_mapping,
            )
        )

        image = load_ir_image(
            image_path,
            args.img_size,
        )

        save_path = (
            output_dir / f"{pt_path.stem}.png"
        )

        stats = save_visualization(
            image=image,
            data=data,
            image_path=image_path,
            save_path=save_path,
            img_size=args.img_size,
            alpha=args.alpha,
        )

        image_mapping.append({
            "response_map": pt_path.name,
            "image_path": str(image_path),
            "mapping_method": mapping_method,
            "dataset_index": (
                int(data["dataset_index"])
                if "dataset_index" in data
                else None
            ),
            **stats,
        })

        print(
            f"{pt_path.name} -> {image_path.name} | "
            f"Mapping={mapping_method} | "
            f"FG={stats['fg_ratio']:.2%} | "
            f"BG={stats['bg_ratio']:.2%} | "
            f"UNC={stats['uncertain_ratio']:.2%}"
        )

    # ==========================================
    # 3. Save image mapping
    # ==========================================

    with open(
        output_dir / "image_mapping.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            image_mapping,
            f,
            indent=4,
            ensure_ascii=False,
        )

    print("\n========== Visualization Finished ==========")
    print(f"Total images: {len(image_mapping)}")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()