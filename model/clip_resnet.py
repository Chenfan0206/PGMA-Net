"""The modified ResNet visual encoder used by CLIP."""
from torch import nn


BACKBONE_SPECS = {
    'RN50': ((3, 4, 6, 3), 1024),
    'RN101': ((3, 4, 23, 3), 512),
}


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        out_channels = channels * self.expansion
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.SyncBatchNorm(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.SyncBatchNorm(channels)
        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()
        self.conv3 = nn.Conv2d(channels, out_channels, 1, bias=False)
        self.bn3 = nn.SyncBatchNorm(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.AvgPool2d(stride),
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.SyncBatchNorm(out_channels),
            )

    def forward(self, x):
        identity = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.avgpool(x)
        x = self.bn3(self.conv3(x))
        if self.downsample is not None:
            identity = self.downsample(identity)
        x += identity
        return self.relu(x)


class CLIPResNet(nn.Module):
    """Return every residual block feature for the mask assembly network."""

    def __init__(self, stage_depths):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.SyncBatchNorm(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.SyncBatchNorm(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.SyncBatchNorm(64),
            nn.ReLU(inplace=True),
        )
        self.stem_pool = nn.AvgPool2d(2)
        in_channels = 64
        for stage, depth in enumerate(stage_depths):
            channels = 64 * 2**stage
            first = Bottleneck(in_channels, channels, stride=1 if stage == 0 else 2)
            in_channels = channels * Bottleneck.expansion
            blocks = [first] + [Bottleneck(in_channels, channels) for _ in range(depth - 1)]
            self.add_module(f'layer{stage + 1}', nn.Sequential(*blocks))

    def forward(self, images):
        x = self.stem_pool(self.stem(images))
        features = []
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            for block in stage:
                x = block(x)
                features.append(x)
        return features
