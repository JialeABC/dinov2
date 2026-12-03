
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import json
from mmdet.structures import DetDataSample
from mmengine.structures import InstanceData

CLASS_NAMES = {
    "vehicle": 0
}

class LabelMeDataset(Dataset):

    def __init__(
        self,
        root,
        split="train",
        img_size=672
    ):

        self.root = Path(root)

        self.images_dir = self.root / "images" / split
        self.labels_dir = self.root / "labels" / split

        self.img_size = img_size

        if img_size % 224 != 0:
            raise ValueError(
                "输入尺寸必须能够被224整除"
            )

        if not self.images_dir.is_dir():
            raise FileNotFoundError(self.images_dir)

        if not self.labels_dir.is_dir():
            raise FileNotFoundError(self.labels_dir)

        # 获取所有图片
        self.image_files = sorted([
            p for p in self.images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {
                ".jpg", ".jpeg", ".png",
                ".bmp", ".tif", ".tiff"
            }
        ])

        if not self.image_files:
            raise RuntimeError(
                f"没有找到图片: {self.images_dir}"
            )

        # 提前检查图片与JSON是否匹配
        for image_path in self.image_files:

            json_path = (
                self.labels_dir /
                (image_path.stem + ".json")
            )

            if not json_path.is_file():
                raise FileNotFoundError(
                    f"缺少JSON标注: {json_path}"
                )
        
        # DINOv2预训练模型的归一化方式
        self.transform = transforms.Compose([

            transforms.Resize(
                (img_size, img_size),
                interpolation=transforms.InterpolationMode.BICUBIC
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            )

        ])

        print(
            f"{split} dataset: "
            f"{len(self.image_files)} images"
        )

    def __len__(self):

        return len(self.image_files)

    def __getitem__(self, index):

        # ------------------------------------------
        # 2.1 读取图片
        # ------------------------------------------

        image_path = self.image_files[index]

        json_path = (
            self.labels_dir /
            (image_path.stem + ".json")
        )

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        ori_w, ori_h = image.size

        # ------------------------------------------
        # 2.2 读取JSON
        # ------------------------------------------

        with open(
            json_path,
            "r",
            encoding="utf-8-sig"
        ) as f:

            annotation = json.load(f)

        json_w = annotation.get(
            "imageWidth", ori_w
        )

        json_h = annotation.get(
            "imageHeight", ori_h
        )

        # 防止图片与标注尺寸不一致
        if json_w != ori_w or json_h != ori_h:

            raise ValueError(
                f"图片与JSON尺寸不一致: {image_path.name}, "
                f"image={(ori_w, ori_h)}, "
                f"json={(json_w, json_h)}"
            )

        # ------------------------------------------
        # 2.3 计算缩放比例
        # ------------------------------------------

        scale_x = self.img_size / ori_w
        scale_y = self.img_size / ori_h

        bboxes = []
        labels = []

        # ------------------------------------------
        # 2.4 解析车辆标注
        # ------------------------------------------

        for shape in annotation["shapes"]:

            label_name = shape["label"]

            if label_name not in CLASS_NAMES:

                raise ValueError(
                    f"未知类别: {label_name}, "
                    f"文件: {json_path}"
                )

            if shape.get("shape_type") != "rectangle":

                raise ValueError(
                    f"不支持的标注类型: {json_path}"
                )

            points = shape["points"]

            if len(points) < 2:

                raise ValueError(
                    f"无效标注: {json_path}"
                )

            # 兼容两个顶点和四个顶点
            xs = [point[0] for point in points]
            ys = [point[1] for point in points]

            # 转换为xyxy，并同步缩放
            x_min = min(xs) * scale_x
            y_min = min(ys) * scale_y

            x_max = max(xs) * scale_x
            y_max = max(ys) * scale_y

            # 防止边界框超出图片
            x_min = max(
                0.0, min(x_min, self.img_size)
            )

            y_min = max(
                0.0, min(y_min, self.img_size)
            )

            x_max = max(
                0.0, min(x_max, self.img_size)
            )

            y_max = max(
                0.0, min(y_max, self.img_size)
            )

             # 检查无效边界框
            if x_max <= x_min or y_max <= y_min:

                raise ValueError(
                    f"无效边界框: {json_path}"
                )

            bboxes.append([
                x_min,
                y_min,
                x_max,
                y_max
            ])

            labels.append(
                CLASS_NAMES[label_name]
            )

        # ------------------------------------------
        # 2.5 图片预处理
        # ------------------------------------------

        image = self.transform(image)

        bboxes = torch.tensor(
            bboxes,
            dtype=torch.float32
        ).reshape(-1, 4)

        labels = torch.tensor(
            labels,
            dtype=torch.long
        )

        # ------------------------------------------
        # 2.6 构建MMDetection标注
        # ------------------------------------------

        data_sample = DetDataSample()

        data_sample.set_metainfo({

            "img_id": index,

            "img_path": str(image_path),

            "ori_shape": (ori_h, ori_w),

            "img_shape": (
                self.img_size,
                self.img_size
            ),

            "pad_shape": (
                self.img_size,
                self.img_size
            ),

            "batch_input_shape": (
                self.img_size,
                self.img_size
            ),

            "scale_factor": (
                scale_x,
                scale_y
            ),

            "flip": False,

            "flip_direction": None

        })

        gt_instances = InstanceData()

        gt_instances.bboxes = bboxes
        gt_instances.labels = labels

        data_sample.gt_instances = gt_instances

        data_sample.ignored_instances = InstanceData(

            bboxes=torch.empty(
                (0, 4),
                dtype=torch.float32
            ),

            labels=torch.empty(
                (0,),
                dtype=torch.long
            )

        )

        return image, data_sample

def detection_collate_fn(batch):
    images, samples = zip(*batch)

    return {
        "img": torch.stack(images),
        "data_samples": list(samples)
    }