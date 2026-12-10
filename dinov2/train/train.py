# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import argparse
import logging
import math
import os
from functools import partial
from unittest import result
from xml.parsers.expat import model

import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F

from fvcore.common.checkpoint import Checkpointer, PeriodicCheckpointer
import torch
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader

from dinov2.data import SamplerType, make_data_loader, make_dataset
from dinov2.data import collate_data_and_cast, DataAugmentationDINO, CellAugmentationDINO, MaskingGenerator
import dinov2.distributed as distributed
from dinov2.fsdp import FSDPCheckpointer
from dinov2.logging import MetricLogger
from dinov2.models import build_model_from_cfg
from dinov2.utils.config import setup
from dinov2.utils.utils import CosineScheduler

from dinov2.train.ssl_meta_arch import SSLMetaArch

from models.prototype.prototype_bank import (
    build_rgb_prototype_bank
)
from models.prototype.dense_matching import (
    DenseCrossModalPrototypeMatching
)

from models.prototype.confidence_mining import (
    ConfidenceAwareSemanticRegionMining
)

from models.prototype.ampkt import (
    AdaptiveMultiPrototypeKnowledgeTransfer
)

from models.prototype.semantic_discrimination import (
    ForegroundBackgroundSemanticDiscrimination
)

from models.dinov2_detector import (
    DINOv2Detector,
    build_data_samples
)
from datasets.json_dataset import (
    LabelMeDataset,
    detection_collate_fn
)
from datasets.unlabeled_ir_dataset import (
    UnlabeledIRDataset
)

import numpy as np

from torch.utils.data import DataLoader
from mmdet.evaluation.functional import eval_map
import cv2
from pathlib import Path

torch.backends.cuda.matmul.allow_tf32 = True  # PyTorch 1.12 sets this to False by default
logger = logging.getLogger("dinov2")


def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("DINOv2 training", add_help=add_help)
    parser.add_argument("--config-file", default="D:/Deeplearning_code/yolov8/dinov2/dinov2/configs/train/vitl16_short.yaml", metavar="FILE", help="path to config file")
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Whether to not attempt to resume from the checkpoint directory. ",
    )
    parser.add_argument("--eval-only", action="store_true", help="perform evaluation only")
    parser.add_argument("--eval", type=str, default="", help="Eval type to perform")
    parser.add_argument(
        "opts",
        help="""
        Modify config options at the end of the command. For Yacs configs, use
        space-separated "PATH.KEY VALUE" pairs.
        For python-based LazyConfig, use "path.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        default="D:/Deeplearning_code/yolov8/dinov2/output",
        type=str,
        help="Output directory to save logs and checkpoints",
    )
    parser.add_argument(
    "--checkpoint",
    type=str,
    default="",
    help="待评估的模型权重路径"
    )

    parser.add_argument(
        "--eval-root",
        type=str,
        default="D:/A_my_study/minyong/dinov2_inf",
        help="验证集或测试集根目录"
    )

    parser.add_argument(
        "--eval-split",
        type=str,
        default="val",
        choices=["val", "test"]
    )

    parser.add_argument(
    "--eval-modality",
    type=str,
    default="ir",
    choices=["rgb", "ir"],
    help="Modality of evaluation dataset"
)

    parser.add_argument(
    "--rgb-root",
    type=str,
    default="D:/A_my_study/minyong/resize/dinov2_dataset",
    help="带标注可见光数据集根目录"
)

    parser.add_argument(
        "--ir-root",
        type=str,
        default="D:/A_my_study/minyong/dinov2_inf",
        help="无标注红外训练数据集根目录"
    )

    parser.add_argument(
        "--ir-batch-size",
        type=int,
        default=4,
        help="红外训练批次大小"
    )


    
    # ==============================================
    # MPCSM: RGB Prototype Bank Construction
    # ==============================================

    parser.add_argument(
        "--build-prototype-bank",
        action="store_true",
        help="Build RGB foreground-background "
            "multi-prototype bank."
    )


    parser.add_argument(
        "--num-fg-prototypes",
        type=int,
        default=8
    )

    parser.add_argument(
        "--num-bg-prototypes",
        type=int,
        default=8
    )

    parser.add_argument(
        "--fg-threshold",
        type=float,
        default=0.3
    )

    parser.add_argument(
        "--bg-threshold",
        type=float,
        default=0.0
    )

    parser.add_argument(
        "--bg-expand-ratio",
        type=float,
        default=1.2
    )

    parser.add_argument(
        "--max-bg-per-image",
        type=int,
        default=64
    )

    parser.add_argument(
        "--max-fg-features",
        type=int,
        default=200000
    )

    parser.add_argument(
        "--max-bg-features",
        type=int,
        default=200000
    )

    parser.add_argument(
        "--prototype-seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--prototype-cluster-device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"]
    )

    
    # ==========================================
    # Prototype Learning Configuration
    # ==========================================

    parser.add_argument(
        "--check-dense-features",
        action="store_true",
        help="Check dense RGB features for prototype learning"
    )

    parser.add_argument(
        "--prototype-layer",
        type=int,
        default=-1,
        choices=[0, 1, 2, 3, -1],
        help="Index of DINOv2 feature layer"
    )

    parser.add_argument(
        "--prototype-batch-size",
        type=int,
        default=2,
        help="Batch size for offline prototype construction"
    )

    # ==========================================
    # Dense Cross-modal Prototype Matching
    # ==========================================

    parser.add_argument(
        "--eval-prototype-matching",
        action="store_true",
        help="Evaluate dense cross-modal prototype matching."
    )

    parser.add_argument(
        "--prototype-bank-path",
        type=str,
        default="output/rgb_prototype_bank.pt",
        help="Path to the RGB prototype bank."
    )

    parser.add_argument(
        "--matching-aggregation",
        type=str,
        default="max",
        choices=["max", "mean", "topk", "soft"],
        help="Multi-prototype similarity aggregation."
    )

    parser.add_argument(
        "--matching-topk",
        type=int,
        default=2
    )

    parser.add_argument(
        "--matching-temperature",
        type=float,
        default=0.1
    )

    parser.add_argument(
        "--matching-max-images",
        type=int,
        default=50,
        help="Maximum number of IR images to visualize."
    )

    parser.add_argument(
        "--matching-output-dir",
        type=str,
        default="output/prototype_matching"
    )

    
    # ==========================================
    # MPCSM: AMPKT Joint Fine-tuning
    # ==========================================

    parser.add_argument(
        "--finetune-ampkt",
        action="store_true",
        help="Enable RGB-IR joint fine-tuning with AMPKT."
    )

    parser.add_argument(
        "--lambda-proto",
        type=float,
        default=0.10,
        help="Weight of IR prototype transfer loss."
    )

    parser.add_argument(
        "--ampkt-temperature",
        type=float,
        default=0.10
    )

    parser.add_argument(
        "--fg-response-threshold",
        type=float,
        default=0.65
    )

    parser.add_argument(
        "--bg-response-threshold",
        type=float,
        default=0.35
    )

    parser.add_argument(
        "--fg-similarity-threshold",
        type=float,
        default=0.50
    )

    parser.add_argument(
        "--bg-similarity-threshold",
        type=float,
        default=0.50
    )

    parser.add_argument(
        "--finetune-lr",
        type=float,
        default=1e-5
    )

    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=10
    )

    parser.add_argument(
    "--finetune-steps-per-epoch",
    type=int,
    default=None
    )

    # ==========================================
    # MPCSM: FGSD Configuration
    # ==========================================

    parser.add_argument(
        "--lambda-fb",
        type=float,
        default=0.0,
        help="Weight of foreground-background discrimination loss."
    )

    parser.add_argument(
        "--discrimination-temperature",
        type=float,
        default=0.10
    )

    parser.add_argument(
        "--fb-loss-mode",
        type=str,
        default="global",
        choices=["global", "balanced"]
    )

    return parser


def build_optimizer(cfg, params_groups):
    return torch.optim.AdamW(params_groups, betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2))


def build_schedulers(cfg):
    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    lr = dict(
        base_value=cfg.optim["lr"],
        final_value=cfg.optim["min_lr"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.optim["warmup_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=0,
    )
    wd = dict(
        base_value=cfg.optim["weight_decay"],
        final_value=cfg.optim["weight_decay_end"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
    )
    momentum = dict(
        base_value=cfg.teacher["momentum_teacher"],
        final_value=cfg.teacher["final_momentum_teacher"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
    )
    teacher_temp = dict(
        base_value=cfg.teacher["teacher_temp"],
        final_value=cfg.teacher["teacher_temp"],
        total_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.teacher["warmup_teacher_temp_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=cfg.teacher["warmup_teacher_temp"],
    )

    lr_schedule = CosineScheduler(**lr)
    wd_schedule = CosineScheduler(**wd)
    momentum_schedule = CosineScheduler(**momentum)
    teacher_temp_schedule = CosineScheduler(**teacher_temp)
    last_layer_lr_schedule = CosineScheduler(**lr)

    last_layer_lr_schedule.schedule[
        : cfg.optim["freeze_last_layer_epochs"] * OFFICIAL_EPOCH_LENGTH
    ] = 0  # mimicking the original schedules

    logger.info("Schedulers ready.")

    return (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    )


def apply_optim_scheduler(optimizer, lr, wd, last_layer_lr):
    for param_group in optimizer.param_groups:
        is_last_layer = param_group["is_last_layer"]
        lr_multiplier = param_group["lr_multiplier"]
        wd_multiplier = param_group["wd_multiplier"]
        param_group["weight_decay"] = wd * wd_multiplier
        param_group["lr"] = (last_layer_lr if is_last_layer else lr) * lr_multiplier


def do_test(cfg, model, iteration):
    new_state_dict = model.teacher.state_dict()

    if distributed.is_main_process():
        iterstring = str(iteration)
        eval_dir = os.path.join(cfg.train.output_dir, "eval", iterstring)
        os.makedirs(eval_dir, exist_ok=True)
        # save teacher checkpoint
        teacher_ckp_path = os.path.join(eval_dir, "teacher_checkpoint.pth")
        torch.save({"teacher": new_state_dict}, teacher_ckp_path)


def visualize_detection(
    sample,
    pred_boxes,
    pred_scores,
    pred_labels,
    save_dir,
    conf_thr=0.25,
    draw_gt=True
):

    # 创建保存目录
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 获取原始图片路径
    image_path = Path(sample.metainfo["img_path"])

    # 读取原始红外图片
    # 使用 imdecode 兼容 Windows 中文路径
    image = cv2.imdecode(
        np.fromfile(str(image_path), dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        print(f"Failed to read image: {image_path}")
        return

    ori_h, ori_w = image.shape[:2]

    # 获取 Resize 后的图片尺寸
    img_h, img_w = sample.metainfo["img_shape"][:2]

    # 将检测框映射回原始图片尺寸
    scale_x = ori_w / img_w
    scale_y = ori_h / img_h

    scale_factor = np.array(
        [scale_x, scale_y, scale_x, scale_y],
        dtype=np.float32
    )

    def convert_box(box):

        box = box * scale_factor

        x1, y1, x2, y2 = box

        x1 = int(np.clip(x1, 0, ori_w - 1))
        y1 = int(np.clip(y1, 0, ori_h - 1))
        x2 = int(np.clip(x2, 0, ori_w - 1))
        y2 = int(np.clip(y2, 0, ori_h - 1))

        return x1, y1, x2, y2

    # 根据图片尺寸设置线宽和字体
    thickness = max(1, round(min(ori_h, ori_w) / 400))
    font_scale = max(0.4, thickness * 0.3)

    # ======================================
    # 1. 绘制真实标注 GT（绿色）
    # ======================================

    if draw_gt:

        gt_boxes = (
            sample.gt_instances.bboxes
            .detach().cpu().numpy()
        )

        for box in gt_boxes:

            x1, y1, x2, y2 = convert_box(box)

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                thickness
            )

    # ======================================
    # 2. 绘制预测结果 Pred（红色）
    # ======================================

    for box, score, label in zip(
        pred_boxes,
        pred_scores,
        pred_labels
    ):

        # 过滤低置信度预测框
        if score < conf_thr:
            continue

        # 单类别 vehicle
        if label != 0:
            continue

        x1, y1, x2, y2 = convert_box(box)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            thickness
        )

        # 类别和置信度
        text = f"vehicle {score:.2f}"

        (text_w, text_h), baseline = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness
        )

        text_y = max(y1, text_h + baseline + 4)

        # 文字背景
        cv2.rectangle(
            image,
            (x1, text_y - text_h - baseline - 4),
            (x1 + text_w + 4, text_y),
            (0, 0, 255),
            -1
        )

        # 绘制文字
        cv2.putText(
            image,
            text,
            (x1 + 2, text_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

    # ======================================
    # 3. 保存可视化结果
    # ======================================

    save_path = save_dir / f"{image_path.stem}.png"

    success, encoded_image = cv2.imencode(
        ".png",
        image
    )

    if success:

        encoded_image.tofile(str(save_path))

    else:

        print(f"Failed to save image: {save_path}")




@torch.no_grad()
def do_evaluate(
    cfg,
    model,
    root,
    split="val",
    img_size=672,
    visualize=False,
    vis_conf_thr=0.25,
    draw_gt=True,
    modality="rgb"
):

    device = next(model.parameters()).device

    # 保存原来的训练状态
    was_training = model.training

    # 切换到评估模式
    model.eval()

    # 保存所有图片的预测结果和真实标注
    det_results = []
    annotations = []

    

    try:

        # 可视化结果保存目录
        vis_save_dir = os.path.join(
            cfg.train.output_dir,
            f"{split}_visualizations"
        )
        
        if visualize:
    
            os.makedirs(
                vis_save_dir,
                exist_ok=True
            )
    
            print(f"Visualization directory: {vis_save_dir}")

        # 构建验证集或测试集
        dataset = LabelMeDataset(
            root=root,
            split=split,
            img_size=img_size
        )

        if len(dataset) == 0:
            raise RuntimeError(f"{split} dataset is empty")

        data_loader = DataLoader(
            dataset=dataset,
            batch_size=2,
            shuffle=False,
            num_workers=0,
            drop_last=False,
            pin_memory=True,
            collate_fn=detection_collate_fn
        )

        # ======================================
        # 1. 遍历验证集，获取所有预测结果
        # ======================================

        for data in data_loader:

            images = data["img"].to(
                device,
                non_blocking=True
            )

            data_samples = [
                sample.to(device)
                for sample in data["data_samples"]
            ]

            # Faster R-CNN 推理
            predictions = model(
                images,
                data_samples=data_samples,
                mode="predict",
                modality=modality
            )

            for pred, sample in zip(
                predictions,
                data_samples
            ):

                # 获取预测结果
                pred_instances = pred.pred_instances

                pred_boxes = (
                    pred_instances.bboxes
                    .detach().cpu().numpy()
                )

                pred_scores = (
                    pred_instances.scores
                    .detach().cpu().numpy()
                )

                pred_labels = (
                    pred_instances.labels
                    .detach().cpu().numpy()
                )

                # ======================================
                # 可视化检测结果
                # ======================================

                if visualize:

                    visualize_detection(
                        sample=sample,
                        pred_boxes=pred_boxes,
                        pred_scores=pred_scores,
                        pred_labels=pred_labels,
                        save_dir=vis_save_dir,
                        conf_thr=vis_conf_thr,
                        draw_gt=draw_gt
                    )

                # 单类别 vehicle
                image_results = []

                for class_id in range(1):

                    mask = pred_labels == class_id

                    class_results = np.concatenate(
                        [
                            pred_boxes[mask],
                            pred_scores[mask, None]
                        ],
                        axis=1
                    )

                    image_results.append(class_results)

                det_results.append(image_results)

                # 获取真实标注
                gt = sample.gt_instances

                annotations.append(dict(
                    bboxes=gt.bboxes.cpu().numpy(),
                    labels=gt.labels.cpu().numpy()
                ))

        # ======================================
        # 2. 计算 mAP@0.5
        # 注意：必须在所有图片推理完成后计算
        # ======================================

        map50, ap_results = eval_map(
            det_results,
            annotations,
            iou_thr=0.5,
            dataset=["vehicle"],
            nproc=1,
            logger="silent"
        )

        # ======================================
        # 3. 计算 Precision 和 Recall
        # ======================================

        conf_thr = 0.25

        # 筛选满足置信度阈值的预测框
        filtered_results = [
            [
                class_dets[
                    class_dets[:, 4] >= conf_thr
                ]
                for class_dets in image_dets
            ]
            for image_dets in det_results
        ]

        _, pr_results = eval_map(
            filtered_results,
            annotations,
            iou_thr=0.5,
            dataset=["vehicle"],
            nproc=1,
            logger="silent"
        )

        # 单类别 vehicle
        class_result = pr_results[0]

        precision_curve = class_result["precision"]
        recall_curve = class_result["recall"]

        precision = (
            float(precision_curve[-1])
            if precision_curve.size > 0
            else 0.0
        )

        recall = (
            float(recall_curve[-1])
            if recall_curve.size > 0
            else 0.0
        )

        # ======================================
        # 4. 计算 mAP@0.75
        # ======================================

        map75, _ = eval_map(
            det_results,
            annotations,
            iou_thr=0.75,
            dataset=["vehicle"],
            nproc=1,
            logger="silent"
        )

        # ======================================
        # 5. 计算 mAP@0.5:0.95
        # 复用已经计算过的 map50 和 map75
        # ======================================

        ap_list = []

        for iou_thr in np.linspace(0.5, 0.95, 10):

            if np.isclose(iou_thr, 0.5):

                ap = map50

            elif np.isclose(iou_thr, 0.75):

                ap = map75

            else:

                ap, _ = eval_map(
                    det_results,
                    annotations,
                    iou_thr=float(iou_thr),
                    dataset=["vehicle"],
                    nproc=1,
                    logger="silent"
                )

            ap_list.append(ap)

        map5095 = float(np.mean(ap_list))

        # ======================================
        # 6. 保存评价指标
        # ======================================

        results = {
            "Precision": precision,
            "Recall": recall,
            "mAP50": float(map50),
            "mAP75": float(map75),
            "mAP50_95": map5095
        }

        # ======================================
        # 7. 输出评价结果
        # ======================================

        print(f"\n========== {split} results ==========")

        print(f"Images:       {len(dataset)}")
        print(f"Confidence:   {conf_thr:.2f}")
        print(f"Precision:    {precision:.4f}")
        print(f"Recall:       {recall:.4f}")
        print(f"mAP@0.5:      {map50:.4f}")
        print(f"mAP@0.75:     {map75:.4f}")
        print(f"mAP@0.5:0.95: {map5095:.4f}")

        print("====================================")

        return results

    finally:

        # 恢复原来的训练状态
        model.train(was_training)

        if getattr(model, "freeze_backbone", False):
            model.backbone.eval()



@torch.no_grad()
def do_check_dense_features(cfg, model, args):
    """
    Stage 1.1:
    Check RGB dense patch features and GT annotations
    before foreground-background prototype construction.
    """

    device = next(model.parameters()).device

    model.eval()

    # ==========================================
    # 1. Build labeled RGB training dataset
    # ==========================================

    rgb_dataset = LabelMeDataset(
        root=args.rgb_root,
        split="train",
        img_size=672
    )

    if len(rgb_dataset) == 0:
        raise RuntimeError("RGB training dataset is empty.")

    rgb_data_loader = DataLoader(
        dataset=rgb_dataset,
        batch_size=args.prototype_batch_size,
        shuffle=False,
        num_workers=0,
        drop_last=False,
        pin_memory=True,
        collate_fn=detection_collate_fn
    )

    print("\n" + "=" * 60)
    print("Stage 1.1: RGB Dense Feature Extraction")
    print("=" * 60)

    print("RGB dataset size:", len(rgb_dataset))
    print("Feature layer:", args.prototype_layer)

    # ==========================================
    # 2. Read one real RGB batch
    # ==========================================

    rgb_data = next(iter(rgb_data_loader))

    rgb_images = rgb_data["img"].to(
        device,
        non_blocking=True
    )

    rgb_data_samples = [
        sample.to(device)
        for sample in rgb_data["data_samples"]
    ]

    B, C, H, W = rgb_images.shape

    print("\n[RGB Input]")
    print("Image shape:", rgb_images.shape)
    print("Image dtype:", rgb_images.dtype)
    print("Image min:", rgb_images.min().item())
    print("Image max:", rgb_images.max().item())

    # ==========================================
    # 3. Extract native DINOv2 patch features
    # ==========================================

    dense_features = model(
        rgb_images,
        mode="dense_features",
        modality="rgb",
        layer_idx=args.prototype_layer,
        normalize=False
    )

    B_feat, D, H_patch, W_patch = dense_features.shape

    print("\n[Dense Features]")
    print("Feature shape:", dense_features.shape)
    print("Feature dimension:", D)
    print("Patch grid:", (H_patch, W_patch))
    print("Patches per image:", H_patch * W_patch)

    print("Feature dtype:", dense_features.dtype)
    print("Feature mean:", dense_features.mean().item())
    print("Feature std:", dense_features.std().item())

    print(
        "Contains NaN:",
        torch.isnan(dense_features).any().item()
    )

    print(
        "Contains Inf:",
        torch.isinf(dense_features).any().item()
    )

    assert B_feat == B
    assert torch.isfinite(dense_features).all()

    patch_size = cfg.student.patch_size

    assert H_patch == H // patch_size
    assert W_patch == W // patch_size

    # ==========================================
    # 4. Check L2 normalization
    # ==========================================

    normalized_features = torch.nn.functional.normalize(
        dense_features.float(),
        p=2,
        dim=1,
        eps=1e-6
    )

    norms = normalized_features.norm(
        p=2,
        dim=1
    )

    print("\n[L2 Normalization]")
    print("Norm mean:", norms.mean().item())
    print("Norm min:", norms.min().item())
    print("Norm max:", norms.max().item())

    assert torch.allclose(
        norms,
        torch.ones_like(norms),
        atol=1e-4
    ), "Invalid normalized feature norms."

    # ==========================================
    # 5. Check GT bounding boxes
    # ==========================================

    total_gt = 0

    print("\n[Ground Truth Annotations]")

    for i, sample in enumerate(rgb_data_samples):

        gt_boxes = sample.gt_instances.bboxes
        gt_labels = sample.gt_instances.labels

        num_gt = len(gt_boxes)
        total_gt += num_gt

        print(f"\nImage {i}:")
        print("Image path:", sample.metainfo.get("img_path"))
        print("Image shape:", sample.metainfo.get("img_shape"))
        print("GT boxes shape:", gt_boxes.shape)
        print("GT labels shape:", gt_labels.shape)
        print("Number of vehicles:", num_gt)

        assert gt_boxes.ndim == 2
        assert gt_boxes.shape[1] == 4
        assert len(gt_labels) == num_gt

        if num_gt == 0:
            continue

        assert torch.isfinite(gt_boxes).all()
        assert (gt_labels == 0).all()

        # Check valid xyxy coordinates
        assert (gt_boxes[:, 2] > gt_boxes[:, 0]).all()
        assert (gt_boxes[:, 3] > gt_boxes[:, 1]).all()

        assert (gt_boxes[:, 0::2] >= 0).all()
        assert (gt_boxes[:, 1::2] >= 0).all()

        assert (gt_boxes[:, 0::2] <= W + 1e-4).all()
        assert (gt_boxes[:, 1::2] <= H + 1e-4).all()

        print("First 3 GT boxes:")
        print(gt_boxes[:3].detach().cpu())

        # ======================================
        # 6. Map GT boxes to the patch grid
        # ======================================

        scale_x = W_patch / W
        scale_y = H_patch / H

        gt_boxes_patch = gt_boxes.float().clone()

        gt_boxes_patch[:, 0::2] *= scale_x
        gt_boxes_patch[:, 1::2] *= scale_y

        print("First 3 GT boxes in patch coordinates:")
        print(gt_boxes_patch[:3].detach().cpu())

        box_widths = (
            gt_boxes_patch[:, 2]
            - gt_boxes_patch[:, 0]
        )

        box_heights = (
            gt_boxes_patch[:, 3]
            - gt_boxes_patch[:, 1]
        )

        print(
            "Mean GT width in patches:",
            box_widths.mean().item()
        )

        print(
            "Mean GT height in patches:",
            box_heights.mean().item()
        )

    print("\n[Summary]")
    print("Total images:", B)
    print("Total GT vehicles:", total_gt)
    print("Feature dimension:", D)
    print("Feature grid:", (H_patch, W_patch))

    if total_gt == 0:
        print("Warning: no vehicles in the sampled batch.")

    print("Dense feature extraction passed.")
    print("=" * 60 + "\n")




@torch.no_grad()
def do_build_prototype_bank(
    cfg,
    model,
    args
):
    """
    Offline RGB multi-prototype bank
    construction for MPCSM.
    """

    device = next(
        model.parameters()
    ).device

    model.eval()

    # ==========================================
    # 1. RGB training dataset only
    # ==========================================

    rgb_dataset = LabelMeDataset(

        root=args.rgb_root,

        split="train",

        img_size=672
    )

    rgb_loader = DataLoader(

        rgb_dataset,

        batch_size=args.prototype_batch_size,

        shuffle=False,

        num_workers=0,

        drop_last=False,

        pin_memory=True,

        collate_fn=detection_collate_fn
    )

    if len(rgb_dataset) == 0:

        raise RuntimeError(
            "RGB training dataset is empty."
        )

    # ==========================================
    # 2. Prototype bank output path
    # ==========================================

    save_path = args.prototype_bank_path

    if not save_path:

        save_path = os.path.join(

            args.output_dir,

            "rgb_prototype_bank.pt"
        )

    # ==========================================
    # 3. Configuration information
    # ==========================================

    print("=" * 60)

    print(
        "MPCSM: RGB Prototype Bank Construction"
    )

    print("=" * 60)

    print("RGB root:", args.rgb_root)

    print(
        "RGB training images:",
        len(rgb_dataset)
    )

    print(
        "Checkpoint:",
        args.checkpoint
    )

    print(
        "Feature layer:",
        args.prototype_layer
    )

    print(
        "FG prototypes:",
        args.num_fg_prototypes
    )

    print(
        "BG prototypes:",
        args.num_bg_prototypes
    )

    print(
        "FG threshold:",
        args.fg_threshold
    )

    print(
        "BG threshold:",
        args.bg_threshold
    )

    print(
        "Output path:",
        save_path
    )

    # ==========================================
    # 4. Build prototype knowledge bank
    # ==========================================

    prototype_bank = build_rgb_prototype_bank(

        model=model,

        data_loader=rgb_loader,

        device=device,

        save_path=save_path,

        layer_idx=args.prototype_layer,

        patch_size=int(
            cfg.student.patch_size
        ),

        fg_threshold=args.fg_threshold,

        bg_threshold=args.bg_threshold,

        bg_expand_ratio=args.bg_expand_ratio,

        max_bg_per_image=args.max_bg_per_image,

        max_fg_features=args.max_fg_features,

        max_bg_features=args.max_bg_features,

        num_fg_prototypes=args.num_fg_prototypes,

        num_bg_prototypes=args.num_bg_prototypes,

        max_iters=100,

        tol=1e-4,

        chunk_size=16384,

        seed=args.prototype_seed,

        cluster_device=(
            args.prototype_cluster_device
        ),

        metadata={

            "checkpoint":
                os.path.abspath(
                    args.checkpoint
                ),

            "rgb_root":
                os.path.abspath(
                    args.rgb_root
                ),

            "dataset_split": "train",

            "dataset_size":
                len(rgb_dataset),

            "image_size": (672, 672),

            "backbone_arch":
                str(cfg.student.arch)
        }
    )

    return prototype_bank


def save_prototype_matching_visualization(
    image,
    result,
    sample_idx,
    save_path
):
    """
    Visualize dense cross-modal prototype matching.

    image:
        [C, H, W]

    result:
        Output of DenseCrossModalPrototypeMatching.
    """

    # ==========================================
    # 1. Prepare IR image
    # ==========================================

    image = image.detach().float().cpu()

    if image.ndim == 3:
        image = image.mean(dim=0)

    image = image.numpy()

    # Display normalization only.
    # Does not affect model input.

    image = (
        image - image.min()
    ) / (
        image.max() - image.min() + 1e-6
    )

    H, W = image.shape

    # ==========================================
    # 2. Extract semantic response maps
    # ==========================================

    fg_score = result["fg_score"][
        sample_idx
    ].detach().float().cpu().numpy()

    bg_score = result["bg_score"][
        sample_idx
    ].detach().float().cpu().numpy()

    semantic_margin = result["semantic_margin"][
        sample_idx
    ].detach().float().cpu().numpy()

    vehicle_response = result["vehicle_response"][
        sample_idx
    ].detach().float().cpu().numpy()

    # Upsample response map for visualization only.

    response_up = F.interpolate(
        result["vehicle_response"][
            sample_idx:sample_idx + 1
        ].unsqueeze(1),
        size=(H, W),
        mode="bilinear",
        align_corners=False
    )

    response_up = (
        response_up[0, 0]
        .detach()
        .float()
        .cpu()
        .numpy()
    )

    # ==========================================
    # 3. Visualization
    # ==========================================

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 10)
    )

    # Original IR image

    axes[0, 0].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[0, 0].set_title(
        "Original IR Image"
    )

    # Foreground similarity

    im1 = axes[0, 1].imshow(
        fg_score,
        cmap="viridis",
        vmin=-1,
        vmax=1
    )

    axes[0, 1].set_title(
        "Foreground Similarity"
    )

    fig.colorbar(
        im1,
        ax=axes[0, 1],
        fraction=0.046,
        pad=0.04
    )

    # Background similarity

    im2 = axes[0, 2].imshow(
        bg_score,
        cmap="viridis",
        vmin=-1,
        vmax=1
    )

    axes[0, 2].set_title(
        "Background Similarity"
    )

    fig.colorbar(
        im2,
        ax=axes[0, 2],
        fraction=0.046,
        pad=0.04
    )

    # Foreground-background margin

    im3 = axes[1, 0].imshow(
        semantic_margin,
        cmap="RdBu_r",
        vmin=-0.5,
        vmax=0.5
    )

    axes[1, 0].set_title(
        "Semantic Margin"
    )

    fig.colorbar(
        im3,
        ax=axes[1, 0],
        fraction=0.046,
        pad=0.04,
        extend="both"
    )

    # Vehicle semantic response

    im4 = axes[1, 1].imshow(
        vehicle_response,
        cmap="jet",
        vmin=0,
        vmax=1
    )

    axes[1, 1].set_title(
        "Vehicle Semantic Response"
    )

    fig.colorbar(
        im4,
        ax=axes[1, 1],
        fraction=0.046,
        pad=0.04
    )

    # Response overlay

    axes[1, 2].imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1
    )

    axes[1, 2].imshow(
        response_up,
        cmap="jet",
        alpha=0.45,
        vmin=0,
        vmax=1
    )

    axes[1, 2].set_title(
        "Semantic Response Overlay"
    )

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()

    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)



@torch.no_grad()
def do_eval_prototype_matching(cfg, model, args):

    print("\n" + "=" * 70)
    print("Dense Cross-modal Prototype Matching")
    print("=" * 70)

    device = next(model.parameters()).device

    model.eval()

    # ==========================================
    # 1. Load RGB prototype bank
    # ==========================================

    bank_path = args.prototype_bank_path

    if not os.path.isfile(bank_path):
        raise FileNotFoundError(bank_path)

    bank = torch.load(
        bank_path,
        map_location="cpu"
    )

    fg_prototypes = bank[
        "foreground"
    ].float().to(device)

    bg_prototypes = bank[
        "background"
    ].float().to(device)

    print("Prototype bank:", bank_path)

    print(
        "FG prototypes:",
        fg_prototypes.shape
    )

    print(
        "BG prototypes:",
        bg_prototypes.shape
    )

    print(
        "Bank metadata:",
        bank.get("metadata", {})
    )

    # ==========================================
    # 2. Build unlabeled IR dataset
    # ==========================================

    ir_dataset = UnlabeledIRDataset(
        root=args.ir_root,
        split="train",
        img_size=672
    )

    ir_loader = DataLoader(
        ir_dataset,
        batch_size=args.ir_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False
    )

    print("IR dataset size:", len(ir_dataset))

    print("IR batch size:", args.ir_batch_size)

    if len(ir_dataset) == 0:
        raise RuntimeError("IR dataset is empty.")

    if args.matching_max_images <= 0:
        raise ValueError(
            "matching-max-images must be positive."
        )

    # ==========================================
    # 3. Initialize dense prototype matcher
    # ==========================================

    matcher = DenseCrossModalPrototypeMatching(
        aggregation=args.matching_aggregation,
        topk=args.matching_topk,
        aggregation_temperature=0.1,
        response_temperature=args.matching_temperature
    ).to(device)

    matcher.eval()

    print(
        "Aggregation:",
        args.matching_aggregation
    )

    print(
        "Response temperature:",
        args.matching_temperature
    )

    # ==========================================
    # 4. Create output directories
    # ==========================================

    output_dir = args.matching_output_dir

    vis_dir = os.path.join(
        output_dir,
        "visualizations"
    )

    maps_dir = os.path.join(
        output_dir,
        "response_maps"
    )

    os.makedirs(vis_dir, exist_ok=True)

    os.makedirs(maps_dir, exist_ok=True)

    # ==========================================
    # 5. Initialize statistics
    # ==========================================

    total_images = 0

    total_tokens = 0

    fg_score_sum = 0.0

    bg_score_sum = 0.0

    margin_sum = 0.0

    response_sum = 0.0

    positive_margin_count = 0

    fg_usage = torch.zeros(
        fg_prototypes.shape[0],
        dtype=torch.long
    )

    bg_usage = torch.zeros(
        bg_prototypes.shape[0],
        dtype=torch.long
    )

    # ==========================================
    # 6. Dense cross-modal prototype matching
    # ==========================================

    for batch_idx, ir_data in enumerate(ir_loader):

        # --------------------------------------
        # 6.1 Obtain IR images
        # --------------------------------------

        if isinstance(ir_data, dict):

            ir_images = ir_data["img"]

        elif isinstance(ir_data, torch.Tensor):

            ir_images = ir_data

        elif isinstance(ir_data, (list, tuple)):

            ir_images = ir_data[0]

        else:

            raise TypeError(
                f"Unsupported IR batch: {type(ir_data)}"
            )

        remaining = (
            args.matching_max_images
            - total_images
        )

        if remaining <= 0:
            break

        ir_images = ir_images[:remaining]

        ir_images = ir_images.to(
            device,
            non_blocking=True
        )

        # --------------------------------------
        # 6.2 Extract native DINOv2 patch features
        # --------------------------------------

        ir_features = model(
            ir_images,
            mode="dense_features",
            modality="ir",
            layer_idx=args.prototype_layer,
            normalize=False
        )

        if not torch.isfinite(ir_features).all():
            raise RuntimeError(
                "Non-finite IR dense features."
            )

        if batch_idx == 0:

            print(
                "IR input shape:",
                ir_images.shape
            )

            print(
                "IR dense feature shape:",
                ir_features.shape
            )

        # --------------------------------------
        # 6.3 Dense prototype matching
        # --------------------------------------

        result = matcher(
            ir_features,
            fg_prototypes,
            bg_prototypes
        )

        

        fg_score = result["fg_score"]

        bg_score = result["bg_score"]

        semantic_margin = result["semantic_margin"]

        vehicle_response = result["vehicle_response"]

        if not torch.isfinite(vehicle_response).all():
            raise RuntimeError(
                "Non-finite semantic response."
            )


        # --------------------------------------
        # 6.4 Collect statistics
        # --------------------------------------

        total_tokens += fg_score.numel()

        fg_score_sum += fg_score.sum().item()

        bg_score_sum += bg_score.sum().item()

        margin_sum += semantic_margin.sum().item()

        response_sum += vehicle_response.sum().item()

        positive_margin_count += (
            semantic_margin > 0
        ).sum().item()

        fg_usage += torch.bincount(
            result["fg_indices"]
            .reshape(-1)
            .cpu(),
            minlength=fg_prototypes.shape[0]
        )

        bg_usage += torch.bincount(
            result["bg_indices"]
            .reshape(-1)
            .cpu(),
            minlength=bg_prototypes.shape[0]
        )

        # --------------------------------------
        # 6.5 Save individual results
        # --------------------------------------

        B = ir_images.shape[0]

        for sample_idx in range(B):

            image_id = f"ir_{total_images:05d}"

            save_path = os.path.join(
                vis_dir,
                image_id + ".png"
            )

            save_prototype_matching_visualization(
                image=ir_images[sample_idx],
                result=result,
                sample_idx=sample_idx,
                save_path=save_path
            )

            # Save original patch-level responses.

            response_data = {

                "fg_similarity":
                    result["fg_similarity"][
                        sample_idx
                    ].cpu(),

                "bg_similarity":
                    result["bg_similarity"][
                        sample_idx
                    ].cpu(),

                "fg_score":
                    fg_score[sample_idx].cpu(),

                "bg_score":
                    bg_score[sample_idx].cpu(),

                "semantic_margin":
                    semantic_margin[
                        sample_idx
                    ].cpu(),

                "vehicle_response":
                    vehicle_response[
                        sample_idx
                    ].cpu(),

                "fg_indices":
                    result["fg_indices"][
                        sample_idx
                    ].cpu(),

                "bg_indices":
                    result["bg_indices"][
                        sample_idx
                    ].cpu(),

                "dataset_index":
                    total_images
            }


            
            torch.save(
                response_data,
                os.path.join(
                    maps_dir,
                    image_id + ".pt"
                )
            )

            total_images += 1

            print(
                f"[{total_images}/"
                f"{args.matching_max_images}] "
                f"FG={fg_score[sample_idx].mean().item():.4f} | "
                f"BG={bg_score[sample_idx].mean().item():.4f} | "
                f"Margin={semantic_margin[sample_idx].mean().item():.4f} | "
                f"Response={vehicle_response[sample_idx].mean().item():.4f}"
            )

        if total_images >= args.matching_max_images:
            break

    # ==========================================
    # 7. Final statistics
    # ==========================================

    if total_tokens == 0:
        raise RuntimeError(
            "No IR tokens were processed."
        )

    stats = {

        "num_images": total_images,

        "num_tokens": total_tokens,

        "mean_fg_similarity":
            fg_score_sum / total_tokens,

        "mean_bg_similarity":
            bg_score_sum / total_tokens,

        "mean_semantic_margin":
            margin_sum / total_tokens,

        "mean_vehicle_response":
            response_sum / total_tokens,

        "positive_margin_ratio":
            positive_margin_count / total_tokens,

        "foreground_prototype_usage":
            fg_usage.tolist(),

        "background_prototype_usage":
            bg_usage.tolist(),

        "aggregation":
            args.matching_aggregation,

        "topk":
            args.matching_topk,

        "aggregation_temperature":
            0.1,

        "temperature":
            args.matching_temperature,

        "prototype_layer":
            args.prototype_layer,

        "checkpoint":
            args.checkpoint,

        "prototype_bank":
            args.prototype_bank_path
    }

    
    # ==========================================
    # 8. Save statistics
    # ==========================================

    import json

    stats_filename = "matching_statistics.json"

    stats_path = os.path.join(
        output_dir,
        stats_filename
    )

    with open(
        stats_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            stats,
            f,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 70)
    print("Dense Prototype Matching Finished")
    print("=" * 70)

    for key, value in stats.items():

        print(f"{key}: {value}")

    print("\nVisualizations:", vis_dir)

    print("Response maps:", maps_dir)

    print("Statistics:", stats_path)

    return stats


def do_train(cfg, model, args, resume=False):
    model.train()
    device = torch.device("cuda")

    # 保持冻结的 Backbone 为 eval 状态
    if getattr(model, "freeze_backbone", False):
        model.backbone.eval()

    # 混合精度训练
    fp16_scaler = torch.cuda.amp.GradScaler(
        enabled=True
    )

    # 获取所有可训练参数
    trainable_params = [
        p for p in model.parameters()
        if p.requires_grad
    ]

    if not trainable_params:
        raise RuntimeError("模型没有可训练参数")

    # 构建优化器参数组
    params_groups = [
        {
            "params": trainable_params,
            "lr_multiplier": 1.0,
            "wd_multiplier": 1.0,
            "is_last_layer": False,
        }
    ]

    optimizer = build_optimizer(
        cfg,
        params_groups
    )

    
    # 检查 AGME 参数是否加入优化器
    optimizer_param_ids = {
        id(p)
        for group in optimizer.param_groups
        for p in group["params"]
    }

    agme_named_params = [
        (name, param)
        for name, param in model.named_parameters()
        if "agme" in name.split(".")
    ]

    assert len(agme_named_params) > 0, (
        "AGME module not found!"
    )

    for name, param in agme_named_params:

        assert param.requires_grad, (
            f"AGME parameter is frozen: {name}"
        )

        assert id(param) in optimizer_param_ids, (
            f"AGME parameter missing: {name}"
        )

    logger.info(
        "All AGME parameters are in optimizer."
    )

    (
            lr_schedule,
            wd_schedule,
            _,
            _,
            last_layer_lr_schedule
        ) = build_schedulers(cfg)
    
    checkpointer = Checkpointer(
        model,
        cfg.train.output_dir,
        optimizer=optimizer,
        save_to_disk=True
    )

    # start_iter = checkpointer.resume_or_load(cfg.MODEL.WEIGHTS, resume=resume).get("iteration", -1) + 1
    
    # ==========================================
    # Initialize training iteration
    # ==========================================

    if args.finetune_ampkt:

        # The trained AGME checkpoint has already
        # been loaded in main().
        #
        # Do not reload cfg.MODEL.WEIGHTS.
        # Do not restore the old optimizer.

        start_iter = 0

        logger.info(
            "AMPKT fine-tuning starts from iteration 0 "
            "using the loaded AGME checkpoint."
        )

    else:

        start_iter = (
            checkpointer.resume_or_load(
                cfg.MODEL.WEIGHTS,
                resume=resume
            ).get("iteration", -1) + 1
        )

    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    max_iter = cfg.optim.epochs * OFFICIAL_EPOCH_LENGTH

    periodic_checkpointer = PeriodicCheckpointer(
        checkpointer,
        period=3 * OFFICIAL_EPOCH_LENGTH,
        max_iter=max_iter,
        max_to_keep=3,
    )

    # setup data preprocessing

    img_size = cfg.crops.global_crops_size
    patch_size = cfg.student.patch_size
    n_tokens = (img_size // patch_size) ** 2
    mask_generator = MaskingGenerator(
        input_size=(img_size // patch_size, img_size // patch_size),
        max_num_patches=0.5 * img_size // patch_size * img_size // patch_size,
    )

    if cfg.train.cell_augmentation:
        data_transform = CellAugmentationDINO(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
        )
    else:
        data_transform = DataAugmentationDINO(
            cfg.crops.global_crops_scale,
            cfg.crops.local_crops_scale,
            cfg.crops.local_crops_number,
            global_crops_size=cfg.crops.global_crops_size,
            local_crops_size=cfg.crops.local_crops_size,
        )

#     # dataset = ImageFolder("D:/A_my_study/minyong/resize/dinov2_dataset", transform=data_transform)
#     dataset = LabelMeDataset(
#         root="D:/A_my_study/minyong/resize/dinov2_dataset",
#         split="train",
#         img_size=672
#     )

#     num_batches = max_iter - start_iter


#     data_loader = make_data_loader(
#     dataset=dataset,
#     batch_size=cfg.train.batch_size_per_gpu,
#     num_workers=cfg.train.num_workers,
#     shuffle=True,
#     seed=cfg.train.seed,
#     sampler_type=SamplerType.INFINITE,
#     sampler_advance=start_iter * cfg.train.batch_size_per_gpu,
#     drop_last=True,
#     collate_fn=detection_collate_fn
# )
    
    # ==========================================
    # 1. RGB Dataset（带标注）
    # ==========================================

    rgb_dataset = LabelMeDataset(
        root=args.rgb_root,
        split="train",
        img_size=672
    )

    # ==========================================
    # 2. IR Dataset（无标注）
    # ==========================================

    ir_dataset = UnlabeledIRDataset(
        root=args.ir_root,
        split="train",
        img_size=672
    )

    # ==========================================
    # 3. RGB DataLoader
    # ==========================================

    rgb_data_loader = make_data_loader(
        dataset=rgb_dataset,
        batch_size=cfg.train.batch_size_per_gpu,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        seed=cfg.train.seed,
        sampler_type=SamplerType.INFINITE,
        sampler_advance=(
            start_iter * cfg.train.batch_size_per_gpu
        ),
        drop_last=True,
        collate_fn=detection_collate_fn
    )

    # ==========================================
    # 4. IR DataLoader
    # ==========================================

    ir_data_loader = make_data_loader(
        dataset=ir_dataset,
        batch_size=args.ir_batch_size,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        seed=cfg.train.seed + 1,
        sampler_type=SamplerType.INFINITE,
        sampler_advance=(
            start_iter * args.ir_batch_size
        ),
        drop_last=True
    )

    # 创建红外数据迭代器
    ir_iterator = iter(ir_data_loader)

    # ==========================================
    # 5. 数据集信息
    # ==========================================

    logger.info(
        f"RGB training images: {len(rgb_dataset)}"
    )

    logger.info(
        f"IR training images: {len(ir_dataset)}"
    )

    logger.info(
        f"RGB batch size: {cfg.train.batch_size_per_gpu}"
    )

    logger.info(
        f"IR batch size: {args.ir_batch_size}"
    )

    assert len(rgb_dataset) > 0
    assert len(ir_dataset) > 0

    
    # ==========================================
    # Initialize MPCSM modules
    # ==========================================

    matcher = None
    miner = None
    transfer = None
    discriminator = None

    fg_prototypes = None
    bg_prototypes = None

    if args.finetune_ampkt:

        # --------------------------------------
        # 1. Load fixed RGB prototype bank
        # --------------------------------------

        bank = torch.load(
            args.prototype_bank_path,
            map_location="cpu"
        )

        fg_prototypes = (
            bank["foreground"]
            .detach()
            .float()
            .to(device)
        )

        bg_prototypes = (
            bank["background"]
            .detach()
            .float()
            .to(device)
        )

        fg_prototypes.requires_grad_(False)
        bg_prototypes.requires_grad_(False)

        if fg_prototypes.ndim != 2:
            raise ValueError(
                "Invalid foreground prototype shape."
            )

        if bg_prototypes.ndim != 2:
            raise ValueError(
                "Invalid background prototype shape."
            )

        if fg_prototypes.shape[1] != 384:
            raise ValueError(
                "Foreground prototype dimension must be 384."
            )

        if bg_prototypes.shape[1] != 384:
            raise ValueError(
                "Background prototype dimension must be 384."
            )

        assert fg_prototypes.shape[0] > 0
        assert bg_prototypes.shape[0] > 0

        assert torch.isfinite(fg_prototypes).all()
        assert torch.isfinite(bg_prototypes).all()

        del bank

        # --------------------------------------
        # 2. Dense Cross-modal Prototype Matching
        # --------------------------------------

        matcher = DenseCrossModalPrototypeMatching(
            aggregation=args.matching_aggregation,
            topk=args.matching_topk,
            aggregation_temperature=0.10,
            response_temperature=args.matching_temperature
        ).to(device)

        # --------------------------------------
        # 3. Confidence-aware Semantic Region Mining
        # --------------------------------------

        miner = ConfidenceAwareSemanticRegionMining(
            fg_response_threshold=(
                args.fg_response_threshold
            ),
            bg_response_threshold=(
                args.bg_response_threshold
            ),
            fg_similarity_threshold=(
                args.fg_similarity_threshold
            ),
            bg_similarity_threshold=(
                args.bg_similarity_threshold
            ),
            use_similarity_constraint=True
        ).to(device)

        # --------------------------------------
        # 4. Adaptive Multi-Prototype Knowledge Transfer
        # --------------------------------------

        transfer = AdaptiveMultiPrototypeKnowledgeTransfer(
            prototype_temperature=args.ampkt_temperature
        ).to(device)

        # --------------------------------------
        # 5. Foreground-Background Semantic
        #    Discrimination
        # --------------------------------------

        if args.lambda_fb > 0:

            discriminator = (
                ForegroundBackgroundSemanticDiscrimination(
                    discrimination_temperature=(
                        args.discrimination_temperature
                    ),
                    loss_mode=args.fb_loss_mode
                ).to(device)
            )

            discriminator.eval()

        matcher.eval()
        miner.eval()
        transfer.eval()

        print("\n" + "=" * 65)
        print("MPCSM Modules Initialized")
        print("=" * 65)

        print("FG prototypes:", fg_prototypes.shape)
        print("BG prototypes:", bg_prototypes.shape)

        print("Matching aggregation:", args.matching_aggregation)
        print("Matching topk:", args.matching_topk)
        print("Matching temperature:", args.matching_temperature)

        print("FG response threshold:", args.fg_response_threshold)
        print("BG response threshold:", args.bg_response_threshold)

        print("FG similarity threshold:", args.fg_similarity_threshold)
        print("BG similarity threshold:", args.bg_similarity_threshold)

        print("AMPKT temperature:", args.ampkt_temperature)
        print("Lambda prototype:", args.lambda_proto)
        
        print("FGSD enabled:", discriminator is not None)
        print("FGSD temperature:", args.discrimination_temperature)
        print("FGSD loss mode:", args.fb_loss_mode)
        print("Lambda FB:", args.lambda_fb)

        print("RGB prototype bank is fixed.")

        print("=" * 65)


    # training loop

    iteration = start_iter

    logger.info("Starting training from iteration {}".format(start_iter))
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metrics_file)
    header = "Training"

    print("epochs =", cfg.optim.epochs)
    print("OFFICIAL_EPOCH_LENGTH =", OFFICIAL_EPOCH_LENGTH)
    print("max_iter =", max_iter)
    print("start_iter =", start_iter)

    best_map = -1.0

    # ======================================
    # 早停策略参数
    # ======================================

    patience = 10
    min_delta = 0.001
    no_improve_count = 0
    early_stop_best = -1.0

    # 每三个 epoch 验证一次
    # eval_period = 3 * OFFICIAL_EPOCH_LENGTH
    if args.finetune_ampkt:
        eval_period = OFFICIAL_EPOCH_LENGTH
    else:
        eval_period = 3 * OFFICIAL_EPOCH_LENGTH

    rgb_val_root = args.rgb_root
    ir_val_root = args.ir_root

    for rgb_data in metric_logger.log_every(
        rgb_data_loader,
        10,
        header,
        max_iter,
        start_iter,
    ):

        if iteration > max_iter:
            return

        # ==========================================
        # RGB 数据：带标注
        # ==========================================

        rgb_images = rgb_data["img"].to(
            device,
            non_blocking=True
        )

        rgb_data_samples = [
            sample.to(device)
            for sample in rgb_data["data_samples"]
        ]

        # current_batch_size = rgb_images.shape[0]

        # ==========================================
        # IR 数据：无标注
        # ==========================================

        ir_data = next(ir_iterator)

        ir_images = ir_data["img"].to(
            device,
            non_blocking=True
        )
        
        # apply schedules

        lr = lr_schedule[iteration]
        wd = wd_schedule[iteration]

        last_layer_lr = last_layer_lr_schedule[iteration]
        apply_optim_scheduler(optimizer, lr, wd, last_layer_lr)
        
        # compute losses

        
        # ======================================
        # 计算双模态训练损失
        # ======================================

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=True):

            # ======================================
            # 1. RGB 有监督检测
            # ======================================

            rgb_losses = model(
                rgb_images,
                data_samples=rgb_data_samples,
                mode="loss",
                modality="rgb"
            )

            loss_dict = {
                name: (
                    value.mean()
                    if isinstance(value, torch.Tensor)
                    else sum(v.mean() for v in value)
                )
                for name, value in rgb_losses.items()
            }

            loss_det = sum(
                v for k, v in loss_dict.items()
                if "loss" in k
            )

            
            # ======================================
            # 2. IR Prototype Knowledge Transfer
            # ======================================

            loss_proto = loss_det.new_zeros(())

            loss_fb = loss_det.new_zeros(())

            num_bg_tokens = 0

            mean_fg_probability = 0.0
            mean_bg_probability = 0.0

            mean_fg_loss = 0.0
            mean_bg_loss = 0.0

            fg_loss_contribution = 0.0
            bg_loss_contribution = 0.0

            fg_loss_share = 0.0
            bg_loss_share = 0.0

            fg_ratio = 0.0
            bg_ratio = 0.0
            uncertain_ratio = 0.0

            num_fg_tokens = 0
            mean_proto_cosine = 0.0
            mean_max_proto_weight = 0.0

            if args.finetune_ampkt:

                # ----------------------------------
                # 2.1 Extract trainable IR features
                # ----------------------------------

                ir_dense_features = model(
                    ir_images,
                    mode="dense_features",
                    modality="ir",
                    layer_idx=args.prototype_layer,
                    normalize=False
                )

                if not ir_dense_features.requires_grad:
                    raise RuntimeError(
                        "IR dense features do not require gradients."
                    )

                if not torch.isfinite(ir_dense_features).all():
                    raise RuntimeError(
                        "Non-finite IR dense features."
                    )

                # ----------------------------------
                # 2.2 DCPM + CSRM
                # ----------------------------------

                # Matching and region selection
                # are detached semantic supervision.

                with torch.no_grad():

                    matching_results = matcher(
                        ir_dense_features.detach(),
                        fg_prototypes,
                        bg_prototypes
                    )

                    mining_results = miner(
                        matching_results
                    )

                # ----------------------------------
                # 2.3 AMPKT loss
                # ----------------------------------

                # Use the original IR features here.
                # Do not detach ir_dense_features.

                transfer_results = transfer(
                    ir_features=ir_dense_features,
                    fg_prototypes=fg_prototypes,
                    matching_results=matching_results,
                    mining_results=mining_results
                )

                loss_proto = transfer_results[
                    "loss_proto"
                ]

                if not torch.isfinite(loss_proto):
                    raise RuntimeError(
                        "Non-finite AMPKT loss."
                    )

                
                # ----------------------------------
                # 2.4 FGSD loss
                # ----------------------------------

                if discriminator is not None:

                    discrimination_results = discriminator(
                        ir_features=ir_dense_features,
                        fg_prototypes=fg_prototypes,
                        bg_prototypes=bg_prototypes,
                        mining_results=mining_results
                    )

                    loss_fb = discrimination_results[
                        "loss_fb"
                    ]

                    if not torch.isfinite(loss_fb):
                        raise RuntimeError(
                            "Non-finite FGSD loss."
                        )

                    if not loss_fb.requires_grad:
                        raise RuntimeError(
                            "FGSD loss does not require gradients."
                        )

                    num_bg_tokens = discrimination_results[
                        "num_bg_tokens"
                    ]

                    mean_fg_probability = discrimination_results[
                        "mean_fg_probability"
                    ]

                    mean_bg_probability = discrimination_results[
                        "mean_bg_probability"
                    ]

                    mean_fg_loss = discrimination_results[
                        "mean_fg_loss"
                    ]

                    mean_bg_loss = discrimination_results[
                        "mean_bg_loss"
                    ]

                    fg_loss_contribution = discrimination_results[
                        "fg_loss_contribution"
                    ]

                    bg_loss_contribution = discrimination_results[
                        "bg_loss_contribution"
                    ]

                    contribution_sum = (
                        fg_loss_contribution
                        + bg_loss_contribution
                    )

                    if contribution_sum > 0:

                        fg_loss_share = (
                            fg_loss_contribution
                            / contribution_sum
                        )

                        bg_loss_share = (
                            bg_loss_contribution
                            / contribution_sum
                        )

                # ----------------------------------
                # 2.4 Statistics
                # ----------------------------------

                fg_ratio = (
                    mining_results["fg_mask"]
                    .float()
                    .mean()
                    .item()
                )

                bg_ratio = (
                    mining_results["bg_mask"]
                    .float()
                    .mean()
                    .item()
                )

                uncertain_ratio = (
                    mining_results["uncertain_mask"]
                    .float()
                    .mean()
                    .item()
                )

                num_fg_tokens = transfer_results[
                    "num_fg_tokens"
                ]

                mean_proto_cosine = transfer_results[
                    "mean_cosine_similarity"
                ]

                mean_max_proto_weight = transfer_results[
                    "mean_max_prototype_weight"
                ]

                if iteration == start_iter:

                    print("\n" + "=" * 65)
                    print("MPCSM Joint Training Check")
                    print("=" * 65)

                    print("RGB images:", rgb_images.shape)
                    print("IR images:", ir_images.shape)

                    print(
                        "IR dense features:",
                        ir_dense_features.shape
                    )

                    print(
                        "IR requires_grad:",
                        ir_dense_features.requires_grad
                    )

                    print("Reliable FG tokens:", num_fg_tokens)

                    print("FG ratio:", fg_ratio)
                    print("BG ratio:", bg_ratio)
                    print("Uncertain ratio:", uncertain_ratio)

                    print("Detection loss:", loss_det.item())
                    print("Prototype loss:", loss_proto.item())

                    if discriminator is not None:

                        print("FGSD loss:", loss_fb.item())

                        print(
                            "Weighted FGSD loss:",
                            args.lambda_fb * loss_fb.item()
                        )

                        print("FGSD mode:", args.fb_loss_mode)
                        print("Reliable BG tokens:", num_bg_tokens)

                        print("Mean FG probability:", mean_fg_probability)
                        print("Mean BG probability:", mean_bg_probability)

                        print("Mean FG loss:", mean_fg_loss)
                        print("Mean BG loss:", mean_bg_loss)

                        print(f"FG loss share: {fg_loss_share:.2%}")
                        print(f"BG loss share: {bg_loss_share:.2%}")

                    print(
                        "Weighted prototype loss:",
                        args.lambda_proto * loss_proto.item()
                    )

                    print("=" * 65)

            # ======================================
            # 3. Joint training objective
            # ======================================

            if args.finetune_ampkt:

                total_loss = (
                    loss_det
                    + args.lambda_proto * loss_proto
                    + args.lambda_fb * loss_fb
                )

            else:

                total_loss = loss_det

            if not torch.isfinite(total_loss):
                raise RuntimeError(
                    "Non-finite total training loss."
                )

        # ======================================
        # 4. 反向传播
        # ======================================

        fp16_scaler.scale(total_loss).backward()

        

        

        # ==========================================
        # AGME Gradient Check
        # ==========================================

        if iteration - start_iter < 5:

            agme_has_valid_gradient = False

            print("\n========== AGME Gradient Check ==========")

            for name, param in agme_named_params:

                grad = param.grad

                if grad is None:

                    print(f"{name}: grad=None")

                    continue

                grad_norm = (
                    grad.detach().float().norm().item()
                    / fp16_scaler.get_scale()
                )

                if (
                    math.isfinite(grad_norm)
                    and grad_norm > 0
                ):
                    agme_has_valid_gradient = True

                print(
                    f"{name}: "
                    f"grad_norm={grad_norm:.8e}"
                )

                
                # 分别检查 RGB 和 IR 模态先验
                if name.endswith("modality_embed"):

                    grad_rgb = (
                        grad[0].detach().float().norm().item()
                        / fp16_scaler.get_scale()
                    )

                    grad_ir = (
                        grad[1].detach().float().norm().item()
                        / fp16_scaler.get_scale()
                    )

                    print(f"RGB embedding grad: {grad_rgb:.8e}")
                    print(f"IR embedding grad:  {grad_ir:.8e}")

                    # 新增：AMPKT 红外模态梯度检查
                    # MPCSM IR modality gradient check
                    if (
                        args.finetune_ampkt
                        and (
                            (
                                args.lambda_proto > 0
                                and num_fg_tokens > 0
                            )
                            or
                            (
                                args.lambda_fb > 0
                                and (
                                    num_fg_tokens
                                    + num_bg_tokens
                                ) > 0
                            )
                        )
                    ):
                        assert math.isfinite(grad_ir), (
                            "Non-finite IR embedding gradient."
                        )

                        if grad_ir == 0:
                            print(
                                "Warning: IR embedding "
                                "gradient is zero."
                            )

            assert agme_has_valid_gradient, (
                "No finite non-zero AGME gradient found."
            )
            # 检查 DINOv2 原始冻结参数
            for name, param in model.backbone.named_parameters():

                if not param.requires_grad:

                    assert param.grad is None, (
                        f"Frozen parameter has gradient: {name}"
                    )

            print("=========================================\n")

        # ======================================
        # 6. 梯度裁剪
        # ======================================

        if cfg.optim.clip_grad:

            fp16_scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=cfg.optim.clip_grad
            )

        # ======================================
        # 7. 更新参数
        # ======================================

        fp16_scaler.step(optimizer)
        fp16_scaler.update()

        # ======================================
        # 8. 记录损失
        # ======================================

        
        metric_logger.update(
            loss=total_loss.detach().item(),

            loss_det=loss_det.detach().item(),

            loss_proto=loss_proto.detach().item(),

            
            loss_fb=loss_fb.detach().item(),

            loss_fb_weighted=(
                args.lambda_fb
                * loss_fb.detach().item()
                if args.finetune_ampkt else 0.0
            ),

            num_bg_tokens=num_bg_tokens,

            fb_fg_probability=mean_fg_probability,
            fb_bg_probability=mean_bg_probability,

            fb_fg_loss=mean_fg_loss,
            fb_bg_loss=mean_bg_loss,

            fb_fg_contribution=fg_loss_contribution,
            fb_bg_contribution=bg_loss_contribution,

            fb_fg_loss_share=fg_loss_share,
            fb_bg_loss_share=bg_loss_share,

            loss_proto_weighted=(
                args.lambda_proto
                * loss_proto.detach().item()
                if args.finetune_ampkt else 0.0
            ),

            loss_rpn_cls=(
                loss_dict["loss_rpn_cls"]
                .detach().item()
            ),

            loss_rpn_bbox=(
                loss_dict["loss_rpn_bbox"]
                .detach().item()
            ),

            loss_cls=(
                loss_dict["loss_cls"]
                .detach().item()
            ),

            loss_bbox=(
                loss_dict["loss_bbox"]
                .detach().item()
            ),

            fg_ratio=fg_ratio,
            bg_ratio=bg_ratio,
            uncertain_ratio=uncertain_ratio,

            num_fg_tokens=num_fg_tokens,

            lr=lr,
            wd=wd
        )

        if args.finetune_ampkt and num_fg_tokens > 0:

            metric_logger.update(
                proto_cosine=mean_proto_cosine,
                proto_max_weight=mean_max_proto_weight
            )
        # ======================================
        # 9. 保存模型
        # ======================================

        periodic_checkpointer.step(iteration)

        # ==============================
        # 定期进行红外验证集评估
        # ==============================

        if (
            (iteration + 1) % eval_period == 0
            or (iteration + 1) == max_iter
        ):

            
            # ======================================
            # Select validation modality
            # ======================================

            if args.finetune_ampkt:

                val_root = ir_val_root
                val_modality = "ir"

            else:

                val_root = rgb_val_root
                val_modality = "rgb"

            val_results = do_evaluate(
                cfg=cfg,
                model=model,
                root=val_root,
                split="val",
                img_size=672,
                modality=val_modality
            )

            current_map = val_results["mAP50"]

            # 保存验证集表现最好的模型
            if current_map > best_map:

                best_map = current_map

                best_model_path = os.path.join(
                    cfg.train.output_dir,
                    "model_best.pth"
                )

                torch.save(
                    {
                        "model": model.state_dict(),
                        "iteration": iteration,
                        "best_map": best_map,
                        "metrics": val_results
                    },
                    best_model_path
                )

                print(
                    f"Best model saved! "
                    f"mAP50={best_map:.4f}"
                )
            
            # ======================================
            # 12. Early Stopping
            # ======================================

            if current_map > early_stop_best + min_delta:

                early_stop_best = current_map
                no_improve_count = 0

                print("Early stopping counter reset.")

            else:

                no_improve_count += 1

                print(
                    f"Early stopping counter: "
                    f"{no_improve_count}/{patience}"
                )


            # 达到早停条件
            if no_improve_count >= patience:

                print("\nEarly stopping triggered!")

                print(
                    f"Stopped at iteration: "
                    f"{iteration + 1}"
                )

                print(
                    f"Stopped at epoch: "
                    f"{(iteration + 1) / OFFICIAL_EPOCH_LENGTH:.2f}"
                )

                print(
                    f"Best mAP50: {best_map:.4f}"
                )

                # 保存早停时的完整训练检查点
                checkpointer.save(
                    "model_early_stop",
                    iteration=iteration,
                    best_map=best_map,
                    early_stop_best=early_stop_best,
                    no_improve_count=no_improve_count
                )

                break
        iteration += 1

    metric_logger.synchronize_between_processes()

    return {
        k: meter.global_avg
        for k, meter in metric_logger.meters.items()
    }


def main(args):

    if args.lambda_fb != 0 and not args.finetune_ampkt:
        raise ValueError(
            "FGSD requires --finetune-ampkt."
        )

    cfg = setup(args)
    cfg.student.arch = "vit_small"
    cfg.student.patch_size = 14
    cfg.student.block_chunks = 0

    student_backbone, teacher_backbone, embed_dim = build_model_from_cfg(cfg)
    checkpoint = torch.load("D:/Deeplearning_code/yolov8/dinov2/weights/dinov2_vits14_pretrain.pth",map_location="cpu",weights_only=True)
    # 加载 DINOv2 官方预训练权重
    missing_keys, unexpected_keys = student_backbone.load_state_dict(
        checkpoint,
        strict=False
    )

    print("Missing keys:", missing_keys)
    print("Unexpected keys:", unexpected_keys)

    # 只允许新增的 AGME 参数缺失
    expected_missing = {
        f"agme.{name}"
        for name in student_backbone.agme.state_dict()
    }

    assert set(missing_keys) == expected_missing, (
        f"Unexpected missing keys: {missing_keys}"
    )

    assert len(unexpected_keys) == 0, (
        f"Unexpected keys: {unexpected_keys}"
    )

    del teacher_backbone


    # [修改] 删除重复加载 DINOv2 预训练权重的代码
    print("DINOv2 预训练权重加载成功！")
    print("Embedding dimension:", embed_dim)

    model = DINOv2Detector(
        backbone=student_backbone,
        freeze_backbone=True,
        num_classes=1
    ).cuda()

    
    # ==========================================
    # 单独解冻 AGME 参数
    # ==========================================

    for param in student_backbone.agme.parameters():
        param.requires_grad = True

    print("\n========== AGME Parameters ==========")

    agme_param_count = 0

    for name, param in student_backbone.agme.named_parameters():

        print(
            f"{name}: "
            f"shape={tuple(param.shape)}, "
            f"requires_grad={param.requires_grad}"
        )

        agme_param_count += param.numel()

    print(f"AGME parameters: {agme_param_count:,}")

    print("=====================================\n")

    logger.info("Model:\n{}".format(model))


    # ==========================================
    # Dense Cross-modal Prototype Matching
    # ==========================================

    if args.eval_prototype_matching:

        checkpoint_path = args.checkpoint

        if not os.path.isfile(checkpoint_path):

            raise FileNotFoundError(
                checkpoint_path
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu"
        )

        model.load_state_dict(
            checkpoint["model"],
            strict=True
        )

        print(
            "Loaded AGME checkpoint:",
            checkpoint_path
        )

        del checkpoint

        model.eval()

        return do_eval_prototype_matching(
            cfg=cfg,
            model=model,
            args=args
        )


    
    # ==============================================
    # MPCSM: Offline RGB Prototype Bank Construction
    # ==============================================

    if args.build_prototype_bank:

        checkpoint_path = args.checkpoint

        if not os.path.isfile(checkpoint_path):

            raise FileNotFoundError(
                checkpoint_path
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu"
        )

        model.load_state_dict(

            checkpoint["model"],

            strict=True
        )

        print(
            "Loaded AGME checkpoint:",
            checkpoint_path
        )

        del checkpoint

        model.eval()

        return do_build_prototype_bank(

            cfg=cfg,

            model=model,

            args=args
        )


    
    # ==========================================
    # Stage 1.1: Dense Feature Extraction Check
    # ==========================================

    if args.check_dense_features:

        checkpoint_path = args.checkpoint

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(checkpoint_path)

        # Load trained AGME detector
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu"
        )

        model.load_state_dict(
            checkpoint["model"],
            strict=True
        )

        print(
            f"Loaded AGME checkpoint: "
            f"{checkpoint_path}"
        )

        del checkpoint

        model.eval()

        return do_check_dense_features(
            cfg=cfg,
            model=model,
            args=args
        )

    # ======================================
    # 单独验证或测试已有模型
    # ======================================

    if args.eval_only:

        device = torch.device("cuda")

        model = model.to(device)

        checkpoint_path = args.checkpoint

        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(checkpoint_path)

        # 加载已经训练好的完整检测模型
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu"
        )

        model.load_state_dict(
            checkpoint["model"],
            strict=True
        )

        print(f"Loaded checkpoint: {checkpoint_path}")

        model.eval()

        # ======================================
        # [新增] 判断是否开启可视化
        # ======================================

        visualize = (args.eval_split == "test")

        print(f"Evaluation split: {args.eval_split}")
        print(f"Dataset root: {args.eval_root}")
        print(f"Visualization: {visualize}")

        # 在指定数据集上进行评估
        results = do_evaluate(
                cfg=cfg,
                model=model,
                root=args.eval_root,
                split=args.eval_split,
                img_size=672,
                visualize=visualize,
                vis_conf_thr=0.25,
                draw_gt=True,
                modality=args.eval_modality
        )

        return results

    # do_train(cfg, model, args=args, resume=not args.no_resume)
    
    # ==========================================
    # AMPKT Joint Fine-tuning
    # ==========================================

    if args.finetune_ampkt:

        if not os.path.isfile(args.checkpoint):
            raise FileNotFoundError(
                args.checkpoint
            )

        if not os.path.isfile(args.prototype_bank_path):
            raise FileNotFoundError(
                args.prototype_bank_path
            )

        if not math.isfinite(args.lambda_proto) or args.lambda_proto < 0:
            raise ValueError(
                "lambda-proto must be finite and non-negative."
            )

        if (
            not math.isfinite(args.lambda_fb)
            or args.lambda_fb < 0
        ):
            raise ValueError(
                "lambda-fb must be finite and non-negative."
            )

        if (
            not math.isfinite(args.discrimination_temperature)
            or args.discrimination_temperature <= 0
        ):
            raise ValueError(
                "discrimination-temperature must be finite and positive."
            )

        if not math.isfinite(args.finetune_lr) or args.finetune_lr <= 0:
            raise ValueError(
                "finetune-lr must be finite and positive."
            )

        if args.finetune_epochs <= 0:
            raise ValueError(
                "finetune-epochs must be positive."
            )

        # Protect the original AGME checkpoint
        checkpoint_dir = Path(
            args.checkpoint
        ).resolve().parent

        output_dir = Path(
            cfg.train.output_dir
        ).resolve()

        if output_dir == checkpoint_dir:
            raise ValueError(
                "Fine-tuning must use a new output directory."
            )

        if (output_dir / "model_best.pth").exists():
            raise FileExistsError(
                "The fine-tuning output directory already "
                "contains model_best.pth. Use a new directory."
            )

        # --------------------------------------
        # Load the trained AGME detector
        # --------------------------------------

        checkpoint = torch.load(
            args.checkpoint,
            map_location="cpu"
        )

        model.load_state_dict(
            checkpoint["model"],
            strict=True
        )

        del checkpoint

        # --------------------------------------
        # Freeze original DINOv2 backbone
        # --------------------------------------

        for param in model.backbone.parameters():
            param.requires_grad = False

        # Unfreeze AGME
        for param in model.backbone.agme.parameters():
            param.requires_grad = True

        # Keep Identity Adapter fixed
        for param in model.modality_adapter.parameters():
            param.requires_grad = False

        # --------------------------------------
        # Fine-tuning configuration
        # --------------------------------------

        cfg.optim.lr = args.finetune_lr
        cfg.optim.min_lr = args.finetune_lr * 0.01

        cfg.optim.epochs = args.finetune_epochs

        if args.finetune_steps_per_epoch is not None:

            if args.finetune_steps_per_epoch <= 0:
                raise ValueError(
                    "finetune-steps-per-epoch must be positive."
                )

            cfg.train.OFFICIAL_EPOCH_LENGTH = (
                args.finetune_steps_per_epoch
            )

        cfg.optim.warmup_epochs = 1

        cfg.optim.freeze_last_layer_epochs = 0

        print("\n" + "=" * 65)
        print("AMPKT Joint Fine-tuning")
        print("=" * 65)

        print("Initial checkpoint:", args.checkpoint)
        print("Prototype bank:", args.prototype_bank_path)
        print("Output directory:", cfg.train.output_dir)

        print("Fine-tuning LR:", cfg.optim.lr)
        print("Fine-tuning epochs:", cfg.optim.epochs)
        print("Lambda prototype:", args.lambda_proto)

        print("Original DINOv2: Frozen")
        print("AGME: Trainable")
        print("Modality Adapter: Fixed")

        print("=" * 65)

        return do_train(
            cfg,
            model,
            args=args,
            resume=False
        )

    # Original training entry
    return do_train(
        cfg,
        model,
        args=args,
        resume=not args.no_resume
    )


if __name__ == "__main__":
    args = get_args_parser(add_help=True).parse_args()
    main(args)
