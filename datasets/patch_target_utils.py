
import torch


def boxes_to_patch_targets(
    boxes,
    img_size=672,
    patch_size=14
):
    """
    Convert vehicle bounding boxes into
    patch-level targets.

    Returns:
        targets: [G, G]

        1  = foreground
        0  = background
       -1  = ignored boundary patch
    """

    grid_size = img_size // patch_size

    targets = torch.zeros(
        (grid_size, grid_size),
        dtype=torch.long
    )

    if boxes.numel() == 0:
        return targets

    for gy in range(grid_size):

        for gx in range(grid_size):

            x1 = gx * patch_size
            y1 = gy * patch_size

            x2 = x1 + patch_size
            y2 = y1 + patch_size

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            intersects = False
            center_inside = False

            for box in boxes:

                bx1, by1, bx2, by2 = (
                    box.tolist()
                )

                overlap_w = max(
                    0.0,
                    min(x2, bx2) - max(x1, bx1)
                )

                overlap_h = max(
                    0.0,
                    min(y2, by2) - max(y1, by1)
                )

                if overlap_w > 0 and overlap_h > 0:
                    intersects = True

                if (
                    bx1 <= cx < bx2
                    and by1 <= cy < by2
                ):
                    center_inside = True

            if center_inside:
                targets[gy, gx] = 1

            elif intersects:
                targets[gy, gx] = -1

    return targets