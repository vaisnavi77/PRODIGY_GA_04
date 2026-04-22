import torch
import torch.nn as nn


class UNetBlock(nn.Module):
    def __init__(self, in_ch, out_ch, down=True, use_bn=True, dropout=False, act="leaky"):
        super().__init__()
        layers = []
        if down:
            layers.append(nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False))
        else:
            layers.append(nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False))
        if use_bn:
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        if dropout:
            layers.append(nn.Dropout(0.5))
        if act == "leaky":
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        else:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class Generator(nn.Module):
    """7-level U-Net: safe for image_size=128"""
    def __init__(self, in_channels=3, out_channels=3, features=64):
        super().__init__()
        # Encoder: 128->64->32->16->8->4->2  (6 steps, bottleneck at 2x2)
        self.e1 = UNetBlock(in_channels, features,   down=True, use_bn=False, act="leaky")  # 64
        self.e2 = UNetBlock(features,    features*2, down=True, use_bn=True,  act="leaky")  # 32
        self.e3 = UNetBlock(features*2,  features*4, down=True, use_bn=True,  act="leaky")  # 16
        self.e4 = UNetBlock(features*4,  features*8, down=True, use_bn=True,  act="leaky")  # 8
        self.e5 = UNetBlock(features*8,  features*8, down=True, use_bn=True,  act="leaky")  # 4
        self.e6 = UNetBlock(features*8,  features*8, down=True, use_bn=True,  act="leaky")  # 2

        # Bottleneck: 2x2 -> 1x1 (no BN!)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(features*8, features*8, 4, 2, 1, bias=False),
            nn.ReLU(inplace=True)
        )

        # Decoder: 1->2->4->8->16->32->64->128
        self.d1 = UNetBlock(features*8,   features*8, down=False, use_bn=True, dropout=True, act="relu")  # 2
        self.d2 = UNetBlock(features*8*2, features*8, down=False, use_bn=True, dropout=True, act="relu")  # 4
        self.d3 = UNetBlock(features*8*2, features*8, down=False, use_bn=True, dropout=True, act="relu")  # 8
        self.d4 = UNetBlock(features*8*2, features*4, down=False, use_bn=True,               act="relu")  # 16
        self.d5 = UNetBlock(features*4*2, features*2, down=False, use_bn=True,               act="relu")  # 32
        self.d6 = UNetBlock(features*2*2, features,   down=False, use_bn=True,               act="relu")  # 64
        self.final = nn.Sequential(
            nn.ConvTranspose2d(features*2, out_channels, 4, 2, 1),  # 128
            nn.Tanh()
        )

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        e5 = self.e5(e4)
        e6 = self.e6(e5)
        b  = self.bottleneck(e6)

        d1 = self.d1(b)
        d2 = self.d2(torch.cat([d1, e6], dim=1))
        d3 = self.d3(torch.cat([d2, e5], dim=1))
        d4 = self.d4(torch.cat([d3, e4], dim=1))
        d5 = self.d5(torch.cat([d4, e3], dim=1))
        d6 = self.d6(torch.cat([d5, e2], dim=1))
        return self.final(torch.cat([d6, e1], dim=1))


class Discriminator(nn.Module):
    def __init__(self, in_channels=3, features=(64, 128, 256, 512)):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels*2, features[0], 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        prev = features[0]
        for feat in features[1:]:
            stride = 1 if feat == features[-1] else 2
            layers += [
                nn.Conv2d(prev, feat, 4, stride, 1, bias=False),
                nn.InstanceNorm2d(feat, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            prev = feat
        layers.append(nn.Conv2d(prev, 1, 4, 1, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x, y):
        return self.model(torch.cat([x, y], dim=1))