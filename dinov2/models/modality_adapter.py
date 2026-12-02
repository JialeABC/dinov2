
import torch
import torch.nn as nn


class RGBAdapter(nn.Module):
    """
    RGB Modality Adapter.

    Architecture:
        RGB Image
            -> 1x1 Conv (3 -> 3)
            -> Adapted RGB Image

    Identity initialization preserves the original
    RGB representation at the beginning of training.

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
            bias=True,
        )

        self._init_weights()

    def _init_weights(self):
        # Identity initialization
        with torch.no_grad():
            nn.init.dirac_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                f"RGBAdapter expects [B, 3, H, W], "
                f"but got {tuple(x.shape)}"
            )

        return self.proj(x)


class IRAdapter(nn.Module):
    """
    Infrared Modality Adapter.

    Architecture:
        IR Image
            -> Channel Check / Repeat
            -> 3x3 Conv (3 -> 16)
            -> GELU
            -> 3x3 Conv (16 -> 3)
            -> Instance Normalization

    Input:  [B, 1/3, H, W]
    Output: [B, 3, H, W]
    """

    def __init__(self, hidden_channels=16):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=3,
            out_channels=hidden_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )

        self.act = nn.GELU()

        self.conv2 = nn.Conv2d(
            in_channels=hidden_channels,
            out_channels=3,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=True,
        )

        self.norm = nn.InstanceNorm2d(
            num_features=3,
            eps=1e-5,
            affine=True,
            track_running_stats=False,
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.zeros_(self.conv1.bias)

        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

        nn.init.ones_(self.norm.weight)
        nn.init.zeros_(self.norm.bias)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                f"IRAdapter expects a 4D tensor, "
                f"but got {tuple(x.shape)}"
            )

        # Convert single-channel IR to three channels.
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        elif x.shape[1] != 3:
            raise ValueError(
                f"IRAdapter expects 1 or 3 channels, "
                f"but got {x.shape[1]}"
            )

        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm(x)

        return x


class ModalityAdapter(nn.Module):
    """
    Asymmetric Modality Adaptation Module.

    Independent RGB and IR adapters followed by
    a shared downstream backbone.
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
                f"Expected 'rgb' or 'ir'."
            )