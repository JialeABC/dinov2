###########有了modality adapter#############

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmengine.config import ConfigDict
from mmengine.structures import InstanceData

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from mmdet.utils import register_all_modules
from models.modality_adapter import ModalityAdapter
from contextlib import contextmanager


register_all_modules(init_default_scope=True)

@MODELS.register_module()
class DINOv2Backbone(nn.Module):

    def __init__(
        self,
        backbone,
        freeze_backbone=True,
        out_indices=(2, 5, 8, 11)
    ):
        super().__init__()

        self.backbone = backbone
        self.freeze_backbone = freeze_backbone

        # ViT-S/14 = 384
        self.embed_dim = backbone.embed_dim

        # Transformer Block索引，从0开始
        self.out_indices = list(out_indices)

        if self.freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()
        
        
        self.modality_adapter = ModalityAdapter(hidden_channels=16)

        self.modality = "rgb"

    def init_weights(self):
        # 已经加载DINOv2预训练权重，
        # 避免MMDetection再次初始化主干
        pass

    @contextmanager
    def use_modality(self, modality):

        modality = modality.lower()

        if modality not in ("rgb", "ir"):
            raise ValueError(
                f"Unsupported modality: {modality}"
            )

        previous_modality = self.modality
        self.modality = modality

        try:
            yield
        finally:
            self.modality = previous_modality

    def train(self, mode=True):
        super().train(mode)

        if self.freeze_backbone:
            self.backbone.eval()

        return self

    
    def extract_features(self, x, modality="rgb"):

        # 1. 模态适配
        x = self.modality_adapter(
            x,
            modality=modality
        )

        # 2. 适配后必须为三通道
        if x.shape[1] != 3:
            raise ValueError(
                "DINOv2 expects three-channel images."
            )

        H, W = x.shape[-2:]

        if H % 224 != 0 or W % 224 != 0:
            raise ValueError(
                f"Invalid image size: {(H, W)}. "
                "H and W must be divisible by 224."
            )

        # 3. 提取共享DINOv2特征
        features = self.backbone.get_intermediate_layers(
            x,
            n=self.out_indices,
            reshape=True,
            return_class_token=False,
            norm=True,
            modality=modality
        )

        return features

    def forward(self, x, modality=None):

        if modality is None:
            modality = self.modality

        H, W = x.shape[-2:]

        f1, f2, f3, f4 = self.extract_features(
            x,
            modality=modality
        )


        # 构建标准检测步长的特征图
        c2 = F.interpolate(
            f1,
            size=(H // 4, W // 4),
            mode="bilinear",
            align_corners=False
        )

        c3 = F.interpolate(
            f2,
            size=(H // 8, W // 8),
            mode="bilinear",
            align_corners=False
        )

        c4 = F.interpolate(
            f3,
            size=(H // 16, W // 16),
            mode="bilinear",
            align_corners=False
        )

        c5 = F.interpolate(
            f4,
            size=(H // 32, W // 32),
            mode="bilinear",
            align_corners=False
        )

        return c2, c3, c4, c5


class DINOv2Detector(nn.Module):

    def __init__(
        self,
        backbone,
        freeze_backbone=True,
        num_classes=1
    ):
        super().__init__()

        dim = backbone.embed_dim

        model_cfg = ConfigDict(

            type="FasterRCNN",

            # ==============================
            # 1. DINOv2 Backbone
            # ==============================
            backbone=dict(
                type="DINOv2Backbone",
                backbone=backbone,
                freeze_backbone=freeze_backbone,
                out_indices=(2, 5, 8, 11)
            ),

            # ==============================
            # 2. FPN Neck
            # ==============================
            neck=dict(
                type="FPN",
                in_channels=[dim, dim, dim, dim],
                out_channels=256,
                num_outs=5
            ),

            # ==============================
            # 3. RPN Head
            # ==============================
            rpn_head=dict(
                type="RPNHead",
                in_channels=256,
                feat_channels=256,

                anchor_generator=dict(
                    type="AnchorGenerator",
                    scales=[8],
                    ratios=[0.5, 1.0, 2.0],
                    strides=[4, 8, 16, 32, 64]
                ),

                bbox_coder=dict(
                    type="DeltaXYWHBBoxCoder",
                    target_means=[0., 0., 0., 0.],
                    target_stds=[1., 1., 1., 1.]
                ),

                loss_cls=dict(
                    type="CrossEntropyLoss",
                    use_sigmoid=True,
                    loss_weight=1.0
                ),

                loss_bbox=dict(
                    type="L1Loss",
                    loss_weight=1.0
                )
            ),

            # ==============================
            # 4. RoI Head
            # ==============================
            roi_head=dict(
                type="StandardRoIHead",

                bbox_roi_extractor=dict(
                    type="SingleRoIExtractor",

                    roi_layer=dict(
                        type="RoIAlign",
                        output_size=7,
                        sampling_ratio=0
                    ),

                    out_channels=256,
                    featmap_strides=[4, 8, 16, 32]
                ),

                bbox_head=dict(
                    type="Shared2FCBBoxHead",
                    in_channels=256,
                    fc_out_channels=1024,
                    roi_feat_size=7,

                    # 只有vehicle一个类别
                    num_classes=num_classes,

                    bbox_coder=dict(
                        type="DeltaXYWHBBoxCoder",
                        target_means=[0., 0., 0., 0.],
                        target_stds=[0.1, 0.1, 0.2, 0.2]
                    ),

                    reg_class_agnostic=False,

                    loss_cls=dict(
                        type="CrossEntropyLoss",
                        use_sigmoid=False,
                        loss_weight=1.0
                    ),

                    loss_bbox=dict(
                        type="L1Loss",
                        loss_weight=1.0
                    )
                )
            ),

            # ==============================
            # 5. Training Configuration
            # ==============================
            train_cfg=dict(

                rpn=dict(
                    assigner=dict(
                        type="MaxIoUAssigner",
                        pos_iou_thr=0.7,
                        neg_iou_thr=0.3,
                        min_pos_iou=0.3,
                        match_low_quality=True,
                        ignore_iof_thr=-1
                    ),

                    sampler=dict(
                        type="RandomSampler",
                        num=256,
                        pos_fraction=0.5,
                        neg_pos_ub=-1,
                        add_gt_as_proposals=False
                    ),

                    allowed_border=-1,
                    pos_weight=-1,
                    debug=False
                ),

                rpn_proposal=dict(
                    nms_pre=2000,
                    max_per_img=1000,
                    nms=dict(
                        type="nms",
                        iou_threshold=0.7
                    ),
                    min_bbox_size=0
                ),

                rcnn=dict(
                    assigner=dict(
                        type="MaxIoUAssigner",
                        pos_iou_thr=0.5,
                        neg_iou_thr=0.5,
                        min_pos_iou=0.5,
                        match_low_quality=False,
                        ignore_iof_thr=-1
                    ),

                    sampler=dict(
                        type="RandomSampler",
                        num=512,
                        pos_fraction=0.25,
                        neg_pos_ub=-1,
                        add_gt_as_proposals=True
                    ),

                    pos_weight=-1,
                    debug=False
                )
            ),

            # ==============================
            # 6. Testing Configuration
            # ==============================
            test_cfg=dict(

                rpn=dict(
                    nms_pre=1000,
                    max_per_img=1000,
                    nms=dict(
                        type="nms",
                        iou_threshold=0.7
                    ),
                    min_bbox_size=0
                ),

                rcnn=dict(
                    score_thr=0.001,
                    nms=dict(
                        type="nms",
                        iou_threshold=0.5
                    ),
                    max_per_img=300
                )
            )
        )

        # 构建完整检测器
        self.detector = MODELS.build(model_cfg)

        # 初始化检测网络
        self.detector.init_weights()

    @property
    def backbone(self):
        return self.detector.backbone.backbone

    @property
    def modality_adapter(self):
        return self.detector.backbone.modality_adapter

    @property
    def neck(self):
        return self.detector.neck

    @property
    def rpn_head(self):
        return self.detector.rpn_head

    @property
    def roi_head(self):
        return self.detector.roi_head

    def extract_features(self, images, modality="rgb"):

        return self.detector.backbone.extract_features(
            images,
            modality=modality
        )

    
    def extract_dense_features(
        self,
        images,
        modality="rgb",
        layer_idx=-1,
        normalize=False
    ):
        """
        Extract native dense patch features for
        cross-modal prototype learning.

        Args:
            images: [B, C, H, W]
            modality: "rgb" or "ir"
            layer_idx: index in extracted feature tuple
            normalize: whether to apply L2 normalization

        Returns:
            dense_features: [B, D, H_patch, W_patch]
        """

        # Reuse the existing feature extraction pipeline
        features = self.extract_features(
            images,
            modality=modality
        )

        # Default: last Transformer feature map
        dense_features = features[layer_idx]

        if dense_features.ndim != 4:
            raise ValueError(
                f"Expected 4D dense features, "
                f"got {dense_features.shape}"
            )

        # Optional channel-wise L2 normalization
        if normalize:
            dense_features = F.normalize(
                dense_features,
                p=2,
                dim=1,
                eps=1e-6
            )

        return dense_features

    
    def forward(
        self,
        images,
        data_samples=None,
        mode=None,
        modality="rgb",
        layer_idx=-1,
        normalize=False
    ):

        if mode is None:
            mode = "loss" if self.training else "predict"

        # Existing multi-layer feature extraction
        if mode == "features":

            return self.extract_features(
                images,
                modality=modality
            )

        # NEW: Dense semantic feature extraction
        if mode == "dense_features":

            return self.extract_dense_features(
                images,
                modality=modality,
                layer_idx=layer_idx,
                normalize=normalize
            )

        # Existing detection pipeline
        with self.detector.backbone.use_modality(modality):

            if mode == "loss":

                if data_samples is None:
                    raise ValueError(
                        "Training requires labeled data_samples."
                    )

                losses = self.detector.loss(
                    images,
                    data_samples
                )

                return losses

            elif mode == "predict":

                if data_samples is None:
                    data_samples = build_data_samples(
                        images
                    )

                predictions = self.detector.predict(
                    images,
                    data_samples,
                    rescale=False
                )

                return predictions

            else:
                raise ValueError(
                    f"Unsupported mode: {mode}"
                )


def build_data_samples(
    images,
    batch_idx=None,
    cls=None,
    bboxes=None
):
    """
    将 YOLO 格式标签转换为 MMDetection DetDataSample。

    images: [B, 3, H, W]
    batch_idx: [N]
    cls: [N, 1]
    bboxes: [N, 4]，归一化 xywh 格式

    推理时可以不传入标签。
    """

    B, C, H, W = images.shape
    device = images.device

    data_samples = []

    for i in range(B):

        data_sample = DetDataSample()

        data_sample.set_metainfo({
            "img_id": i,
            "img_shape": (H, W),
            "ori_shape": (H, W),
            "pad_shape": (H, W),
            "batch_input_shape": (H, W),
            "scale_factor": (1.0, 1.0),
            "flip": False
        })

        if batch_idx is not None:

            mask = batch_idx.reshape(-1) == i

            labels = cls.reshape(-1)[mask].long()

            boxes = bboxes.reshape(-1, 4)[mask]
            boxes = boxes.float().clone()

            # YOLO归一化坐标转换为像素坐标
            boxes[:, 0] *= W
            boxes[:, 1] *= H
            boxes[:, 2] *= W
            boxes[:, 3] *= H

            # xywh -> xyxy
            xyxy = torch.zeros_like(boxes)

            xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
            xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
            xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
            xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

            # 限制边界框范围
            xyxy[:, 0::2].clamp_(0, W)
            xyxy[:, 1::2].clamp_(0, H)

            # 过滤无效边界框
            valid = (
                (xyxy[:, 2] > xyxy[:, 0]) &
                (xyxy[:, 3] > xyxy[:, 1])
            )

            gt_instances = InstanceData()

            gt_instances.bboxes = xyxy[valid]
            gt_instances.labels = labels[valid]

            data_sample.gt_instances = gt_instances

            data_sample.ignored_instances = InstanceData(
                bboxes=torch.empty(
                    (0, 4),
                    dtype=torch.float32,
                    device=device
                ),
                labels=torch.empty(
                    (0,),
                    dtype=torch.long,
                    device=device
                )
            )

        data_samples.append(data_sample)

    return data_samples