import torch
from torch import nn

class DropPath(nn.Module):
    # (Keep your existing DropPath implementation)
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0:
            random_tensor = random_tensor / keep_prob
        return x * random_tensor

class BEVNeXtBlock(nn.Module):
    """ConvNeXt block adapted for Sparse BEV feature maps (using BatchNorm)."""
    def __init__(self, channels: int, drop_path: float = 0.0, layer_scale_init_value: float = 1e-6):
        super().__init__()
        # 3x3 depthwise conv (Reduced from 7x7 to better preserve sparse pedestrian signals)
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=True)
        # Switched LayerNorm to BatchNorm2d for sparse data preservation
        self.norm = nn.BatchNorm2d(channels, eps=1e-3, momentum=0.01)
        
        # Inverted bottleneck with biases enabled for better expressiveness in sparse layers
        self.pwconv1 = nn.Conv2d(channels, 4 * channels, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(4 * channels, channels, kernel_size=1, bias=True)
        
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(channels))
        self.drop_path = nn.Identity() if drop_path <= 0.0 else DropPath(drop_path)

    def forward(self, x):
        shortcut = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma.view(1, -1, 1, 1) * x
        x = self.drop_path(x)
        return shortcut + x

class BEVNeXt(nn.Module):
    def __init__(
        self,
        in_channels=128,
        out_channels=[128, 128, 256], # Matched SECOND capacity
        layer_nums=[3, 5, 5],
        layer_strides=[2, 2, 2],
        layer_scale_init_value=1e-6,
        drop_path_rate=0.0,
    ):
        super().__init__()
        assert len(layer_strides) == len(layer_nums)
        assert len(out_channels) == len(layer_nums)

        downsample_layers = []
        stages = []

        in_dims = [in_channels, *out_channels[:-1]]
        total_blocks = sum(layer_nums)
        block_idx = 0

        for stage_idx, depth in enumerate(layer_nums):
            stride = layer_strides[stage_idx]
            in_dim = in_dims[stage_idx]
            out_dim = out_channels[stage_idx]

            # Fixed Downsampling: 3x3 overlapping conv + BatchNorm instead of 2x2 non-overlapping + LayerNorm
            downsample_layers.append(
                nn.Sequential(
                    nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=stride, padding=1, bias=False),
                    nn.BatchNorm2d(out_dim, eps=1e-3, momentum=0.01)
                )
            )

            blocks = []
            for _ in range(depth):
                block_drop_path = drop_path_rate * block_idx / (total_blocks - 1) if total_blocks > 1 else 0.0
                blocks.append(
                    BEVNeXtBlock(
                        channels=out_dim,
                        drop_path=block_drop_path,
                        layer_scale_init_value=layer_scale_init_value,
                    )
                )
                block_idx += 1
            stages.append(nn.Sequential(*blocks))

        self.downsample_layers = nn.ModuleList(downsample_layers)
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        outs = []
        for downsample, stage in zip(self.downsample_layers, self.stages):
            x = downsample(x)
            x = stage(x)
            outs.append(x)
        return tuple(outs)