##########只用RGB Adapter不用IR Adapter###########

import torch
import torch.nn as nn


class ModalityAdapter(nn.Module):

    def __init__(self, hidden_channels=16):
        super().__init__()

        # 原来的 Adapter，暂时关闭
        # self.rgb_adapter = RGBAdapter()
        # self.ir_adapter = IRAdapter(
        #     hidden_channels=hidden_channels
        # )

        # 使用恒等映射代替 Adapter
        self.rgb_adapter = nn.Identity()
        self.ir_adapter = nn.Identity()

    def forward(self, x, modality="rgb"):

        modality = modality.lower()

        if modality == "rgb":

            return self.rgb_adapter(x)

        elif modality == "ir":

            # 单通道红外图像复制为三通道
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)

            return self.ir_adapter(x)

        else:

            raise ValueError(
                f"Unsupported modality: {modality}"
            )


############IR Adapter使用残差#############
import torch
import torch.nn as nn


# ==================================================
# 1. RGB Identity Branch
# ==================================================

class RGBAdapter(nn.Module):
    """
    RGB 分支不进行任何可学习的变换。

    直接保留原始 RGB 图像，
    避免破坏 DINOv2 的预训练输入分布。
    """

    def __init__(self):
        super().__init__()

        self.identity = nn.Identity()

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input, got {tuple(x.shape)}"
            )

        if x.shape[1] != 3:
            raise ValueError(
                f"RGBAdapter expects 3 channels, "
                f"but got {x.shape[1]}"
            )

        return self.identity(x)


# # ==================================================
# # 2. IR Residual Adapter
# # ==================================================

# class IRAdapter(nn.Module):
#     """
#     Infrared Residual Adapter.

#     Output = x + alpha * Adapter(x)

#     通过零初始化最后一层卷积，
#     保证初始状态下不改变原始 IR 图像。
#     """

#     def __init__(
#         self,
#         hidden_channels=16,
#         alpha=0.1
#     ):
#         super().__init__()

#         self.alpha = alpha

#         # 第一层卷积：3 -> hidden_channels
#         self.conv1 = nn.Conv2d(
#             in_channels=3,
#             out_channels=hidden_channels,
#             kernel_size=3,
#             stride=1,
#             padding=1,
#             bias=True
#         )

#         # 非线性映射
#         self.act = nn.GELU()

#         # 第二层卷积：hidden_channels -> 3
#         self.conv2 = nn.Conv2d(
#             in_channels=hidden_channels,
#             out_channels=3,
#             kernel_size=3,
#             stride=1,
#             padding=1,
#             bias=True
#         )

#         self._init_weights()

#     def _init_weights(self):

#         # 第一层 Xavier 初始化
#         nn.init.xavier_uniform_(self.conv1.weight)
#         nn.init.zeros_(self.conv1.bias)

#         # 最后一层零初始化
#         nn.init.zeros_(self.conv2.weight)
#         nn.init.zeros_(self.conv2.bias)

#     def forward(self, x):

#         if x.ndim != 4:
#             raise ValueError(
#                 f"Expected 4D input, got {tuple(x.shape)}"
#             )

#         # 单通道红外复制为三通道
#         if x.shape[1] == 1:
#             x = x.repeat(1, 3, 1, 1)

#         elif x.shape[1] != 3:
#             raise ValueError(
#                 f"IRAdapter expects 1 or 3 channels, "
#                 f"but got {x.shape[1]}"
#             )

#         # 保留原始红外信息
#         identity = x

#         # 特征提取
#         residual = self.conv1(x)

#         residual = self.act(residual)

#         residual = self.conv2(residual)

#         # 残差适配
#         output = identity + self.alpha * residual

#         return output


# # ==================================================
# # 3. Unified Modality Adapter
# # ==================================================

# class ModalityAdapter(nn.Module):
#     """
#     RGB -> Identity
#     IR  -> Residual CNN Adapter

#     两个分支均输出 [B, 3, H, W]，
#     供共享 DINOv2 Backbone 使用。
#     """

#     def __init__(
#         self,
#         hidden_channels=16,
#         alpha=0.1
#     ):
#         super().__init__()

#         # RGB 不进行适配
#         self.rgb_adapter = RGBAdapter()

#         # IR 使用残差适配
#         self.ir_adapter = IRAdapter(
#             hidden_channels=hidden_channels,
#             alpha=alpha
#         )

#     def forward(self, x, modality="rgb"):

#         modality = modality.lower()

#         if modality == "rgb":

#             return self.rgb_adapter(x)

#         elif modality == "ir":

#             return self.ir_adapter(x)

#         else:

#             raise ValueError(
#                 f"Unsupported modality: {modality}. "
#                 "Expected 'rgb' or 'ir'."
#             )
