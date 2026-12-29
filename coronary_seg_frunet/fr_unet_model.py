"""
Standalone FR-UNet (Full-Resolution Network) architecture for 2D vessel segmentation.

Reference:
    W. Liu et al., "Full-Resolution Network and Dual-Threshold Iteration for Retinal Vessel
    and Coronary Angiograph Segmentation", IEEE JBHI, 2022.
    Official repo: https://github.com/lseventeen/FR-UNet

This file is self-contained (pure PyTorch, no `timm` dependency) and matches the exact
state_dict keys of official `pretrained_weights/DCA1/checkpoint-epoch40.pth`.
"""

import torch
import torch.nn as nn


class InitWeights_He:
    def __init__(self, neg_slope: float = 1e-2):
        self.neg_slope = neg_slope

    def __call__(self, module: nn.Module):
        if isinstance(module, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
            nn.init.kaiming_normal_(module.weight, a=self.neg_slope)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=self.neg_slope)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)


class conv(nn.Module):
    def __init__(self, in_c: int, out_c: int, dp: float = 0.0):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.conv = nn.Sequential(
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.Dropout2d(dp),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.Dropout2d(dp),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class feature_fuse(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv11 = nn.Conv2d(in_c, out_c, kernel_size=1, padding=0, bias=False)
        self.conv33 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False)
        self.conv33_di = nn.Conv2d(in_c, out_c, kernel_size=3, padding=2, bias=False, dilation=2)
        self.norm = nn.BatchNorm2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv11(x) + self.conv33(x) + self.conv33_di(x))


class up(nn.Module):
    def __init__(self, in_c: int, out_c: int, dp: float = 0.0):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, kernel_size=2, padding=0, stride=2, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.1, inplace=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(x)


class down(nn.Module):
    def __init__(self, in_c: int, out_c: int, dp: float = 0.0):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=2, padding=0, stride=2, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(x)


class block(nn.Module):
    def __init__(
        self,
        in_c: int,
        out_c: int,
        dp: float = 0.0,
        is_up: bool = False,
        is_down: bool = False,
        fuse: bool = False,
    ):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        if fuse:
            self.fuse = feature_fuse(in_c, out_c)
        else:
            self.fuse = nn.Conv2d(in_c, out_c, kernel_size=1, stride=1)

        self.is_up = is_up
        self.is_down = is_down
        self.conv = conv(out_c, out_c, dp=dp)
        if self.is_up:
            self.up = up(out_c, out_c // 2)
        if self.is_down:
            self.down = down(out_c, out_c * 2)

    def forward(self, x: torch.Tensor):
        if self.in_c != self.out_c:
            x = self.fuse(x)
        x = self.conv(x)
        if not self.is_up and not self.is_down:
            return x
        elif self.is_up and not self.is_down:
            return x, self.up(x)
        elif not self.is_up and self.is_down:
            return x, self.down(x)
        else:
            return x, self.up(x), self.down(x)


class FR_UNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 1,
        num_channels: int = 1,
        feature_scale: int = 2,
        dropout: float = 0.2,
        fuse: bool = True,
        out_ave: bool = True,
    ):
        super().__init__()
        self.out_ave = out_ave
        filters = [int(x / feature_scale) for x in [64, 128, 256, 512, 1024]]

        self.block1_3 = block(num_channels, filters[0], dp=dropout, is_up=False, is_down=True, fuse=fuse)
        self.block1_2 = block(filters[0], filters[0], dp=dropout, is_up=False, is_down=True, fuse=fuse)
        self.block1_1 = block(filters[0] * 2, filters[0], dp=dropout, is_up=False, is_down=True, fuse=fuse)
        self.block10 = block(filters[0] * 2, filters[0], dp=dropout, is_up=False, is_down=True, fuse=fuse)
        self.block11 = block(filters[0] * 2, filters[0], dp=dropout, is_up=False, is_down=True, fuse=fuse)
        self.block12 = block(filters[0] * 2, filters[0], dp=dropout, is_up=False, is_down=False, fuse=fuse)
        self.block13 = block(filters[0] * 2, filters[0], dp=dropout, is_up=False, is_down=False, fuse=fuse)

        self.block2_2 = block(filters[1], filters[1], dp=dropout, is_up=True, is_down=True, fuse=fuse)
        self.block2_1 = block(filters[1] * 2, filters[1], dp=dropout, is_up=True, is_down=True, fuse=fuse)
        self.block20 = block(filters[1] * 3, filters[1], dp=dropout, is_up=True, is_down=True, fuse=fuse)
        self.block21 = block(filters[1] * 3, filters[1], dp=dropout, is_up=True, is_down=False, fuse=fuse)
        self.block22 = block(filters[1] * 3, filters[1], dp=dropout, is_up=True, is_down=False, fuse=fuse)

        self.block3_1 = block(filters[2], filters[2], dp=dropout, is_up=True, is_down=True, fuse=fuse)
        self.block30 = block(filters[2] * 2, filters[2], dp=dropout, is_up=True, is_down=False, fuse=fuse)
        self.block31 = block(filters[2] * 3, filters[2], dp=dropout, is_up=True, is_down=False, fuse=fuse)

        self.block40 = block(filters[3], filters[3], dp=dropout, is_up=True, is_down=False, fuse=fuse)

        self.final1 = nn.Conv2d(filters[0], num_classes, kernel_size=1, padding=0, bias=True)
        self.final2 = nn.Conv2d(filters[0], num_classes, kernel_size=1, padding=0, bias=True)
        self.final3 = nn.Conv2d(filters[0], num_classes, kernel_size=1, padding=0, bias=True)
        self.final4 = nn.Conv2d(filters[0], num_classes, kernel_size=1, padding=0, bias=True)
        self.final5 = nn.Conv2d(filters[0], num_classes, kernel_size=1, padding=0, bias=True)
        self.fuse = nn.Conv2d(5, num_classes, kernel_size=1, padding=0, bias=True)

        self.apply(InitWeights_He())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1_3, x_down1_3 = self.block1_3(x)
        x1_2, x_down1_2 = self.block1_2(x1_3)
        x2_2, x_up2_2, x_down2_2 = self.block2_2(x_down1_3)
        x1_1, x_down1_1 = self.block1_1(torch.cat([x1_2, x_up2_2], dim=1))
        x2_1, x_up2_1, x_down2_1 = self.block2_1(torch.cat([x_down1_2, x2_2], dim=1))
        x3_1, x_up3_1, x_down3_1 = self.block3_1(x_down2_2)
        x10, x_down10 = self.block10(torch.cat([x1_1, x_up2_1], dim=1))
        x20, x_up20, x_down20 = self.block20(torch.cat([x_down1_1, x2_1, x_up3_1], dim=1))
        x30, x_up30 = self.block30(torch.cat([x_down2_1, x3_1], dim=1))
        _, x_up40 = self.block40(x_down3_1)
        x11, x_down11 = self.block11(torch.cat([x10, x_up20], dim=1))
        x21, x_up21 = self.block21(torch.cat([x_down10, x20, x_up30], dim=1))
        _, x_up31 = self.block31(torch.cat([x_down20, x30, x_up40], dim=1))
        x12 = self.block12(torch.cat([x11, x_up21], dim=1))
        _, x_up22 = self.block22(torch.cat([x_down11, x21, x_up31], dim=1))
        x13 = self.block13(torch.cat([x12, x_up22], dim=1))
        if self.out_ave:
            output = (
                self.final1(x1_1)
                + self.final2(x10)
                + self.final3(x11)
                + self.final4(x12)
                + self.final5(x13)
            ) / 5.0
        else:
            output = self.final5(x13)
        return output
