
import torch
import torch.nn as nn


# ==================================================
# 1. RGB Adapter
# ==================================================

class RGBAdapter(nn.Module):
    """
    RGB Modality Adapter

    使用 1×1 卷积进行轻量级模态适配，
    通过恒等初始化保留原始 RGB 表征。

    Input:  [B, 3, H, W]
    Output: [B, 3, H, W]
    """

    def __init__(self):
        super().__init__()

        self.proj = nn.Conv2d(
            in_channels=3,
            out_channels=3,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True
        )

        self._init_weights()

    def _init_weights(self):
        """
        恒等初始化：
        初始状态下 RGB Adapter 不改变输入。
        """

        with torch.no_grad():

            nn.init.dirac_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(
                f"RGBAdapter expects a 4D tensor, "
                f"but got shape {tuple(x.shape)}"
            )

        if x.shape[1] != 3:
            raise ValueError(
                f"RGBAdapter expects 3 channels, "
                f"but got {x.shape[1]}"
            )

        x = self.proj(x)

        return x


# ==================================================
# 2. IR Adapter
# ==================================================

class IRAdapter(nn.Module):
    """
    Infrared Modality Adapter

    使用两层轻量级 3×3 卷积进行红外模态适配，
    并通过 Instance Normalization 调整特征分布。

    Input:  [B, 1/3, H, W]
    Output: [B, 3, H, W]
    """

    def __init__(self, hidden_channels=16):
        super().__init__()

        # 第一层卷积：3 -> 16
        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=hidden_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True
        )

        # 非线性激活
        self.act = nn.GELU()

        # 第二层卷积：16 -> 3
        self.conv2 = nn.Conv2d(
            in_channels=hidden_channels,
            out_channels=3,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True
        )

        # 实例归一化
        self.norm = nn.InstanceNorm2d(
            num_features=3,
            eps=1e-5,
            affine=True,
            track_running_stats=False
        )

        self._init_weights()

    def _init_weights(self):

        # 卷积层采用 Xavier 初始化
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)

        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

        # Instance Normalization 初始化
        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(
                f"IRAdapter expects a 4D tensor, "
                f"but got shape {tuple(x.shape)}"
            )

        # 单通道红外图像复制为三通道
        if x.shape[1] == 1:

            x = x.repeat(1, 3, 1, 1)

        # 三通道红外图像直接输入
        elif x.shape[1] != 3:

            raise ValueError(
                f"IRAdapter expects 1 or 3 channels, "
                f"but got {x.shape[1]}"
            )

        # 局部特征提取
        x = self.conv1(x)

        # 非线性映射
        x = self.act(x)

        # 映射回三通道
        x = self.conv2(x)

        # 模态分布归一化
        x = self.norm(x)

        return x


# ==================================================
# 3. Unified Modality Adapter
# ==================================================

class ModalityAdapter(nn.Module):
    """
    Unified RGB-IR Modality Adapter

    根据输入模态选择对应的 Adapter。

    RGB -> RGBAdapter
    IR  -> IRAdapter

    两个分支均输出 [B, 3, H, W]，
    供后续共享 DINOv2 Backbone 使用。
    """

    def __init__(self, hidden_channels=16):
        super().__init__()

        self.rgb_adapter = RGBAdapter()

        self.ir_adapter = IRAdapter(
            hidden_channels=hidden_channels
        )

    def forward(self, x, modality="rgb"):

        modality = modality.lower()

        if modality == "rgb":

            return self.rgb_adapter(x)

        elif modality == "ir":

            return self.ir_adapter(x)

        else:

            raise ValueError(
                f"Unsupported modality: {modality}. "
                "Expected 'rgb' or 'ir'."
            )