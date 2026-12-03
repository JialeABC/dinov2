
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class UnlabeledIRDataset(Dataset):
    """
    无标注红外数据集。

    只读取：
        root/images/train/

    不读取任何 JSON 标注。
    """

    IMG_EXTENSIONS = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff"
    }

    def __init__(
        self,
        root,
        split="train",
        img_size=672,
        transform=None
    ):
        super().__init__()

        self.root = Path(root)
        self.split = split
        self.img_size = img_size
        self.transform = transform

        self.img_dir = (
            self.root / "images" / split
        )

        if not self.img_dir.is_dir():
            raise FileNotFoundError(
                f"Image directory not found: {self.img_dir}"
            )

        self.img_paths = sorted([
            path
            for path in self.img_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in self.IMG_EXTENSIONS
        ])

        if len(self.img_paths) == 0:
            raise RuntimeError(
                f"No infrared images found: {self.img_dir}"
            )

        print(
            f"[IR Dataset] split={self.split}, "
            f"images={len(self.img_paths)}"
        )

    def __len__(self):

        return len(self.img_paths)

    def __getitem__(self, index):

        img_path = self.img_paths[index]

        # 兼容 Windows 中文路径
        image = cv2.imdecode(
            np.fromfile(
                str(img_path),
                dtype=np.uint8
            ),
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise RuntimeError(
                f"Failed to read image: {img_path}"
            )

        # BGR -> RGB
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        # Resize
        image = cv2.resize(
            image,
            (self.img_size, self.img_size),
            interpolation=cv2.INTER_LINEAR
        )

        if self.transform is not None:

            image = self.transform(image)

        else:

            # HWC -> CHW
            image = torch.from_numpy(
                image
            ).permute(2, 0, 1).contiguous()

            # uint8 -> float32, [0, 1]
            image = image.float() / 255.0

        return {
            "img": image,
            "img_path": str(img_path),
            "modality": "ir"
        }