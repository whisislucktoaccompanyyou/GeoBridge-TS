"""RGB models, including a discrete rotation/scale Fourier convolution.

The RSF variant adapts the principle of doi:10.1109/TNNLS.2025.3560082
to integer scales on a square pixel grid. No continuous equivariance is assumed.
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def d4_transform(x: torch.Tensor, turns: int = 0, reflect: bool = False) -> torch.Tensor:
    """Apply R**turns F**reflect, where F flips the horizontal axis."""
    if reflect:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, turns % 4, dims=(-2, -1))


def _fourier_basis(size):
    """Orthonormal real 2-D Fourier basis on an odd square, centered at zero."""
    grid = torch.arange(size, dtype=torch.float64) - size // 2
    waves = [torch.ones_like(grid) / math.sqrt(size)]
    for k in range(1, size//2+1):
        phase = (2 * math.pi * k / size) * grid
        waves.extend([math.sqrt(2 / size) * phase.cos(), math.sqrt(2 / size) * phase.sin()])
    basis = torch.stack(waves)
    return torch.einsum('iy,jx->ijyx', basis, basis).reshape(size**2, size**2).float()


class RSFConv2d(nn.Module):
    """Steer one learned Fourier expansion over D4 and two integer scales.

    The bank has a group axis. A quarter turn permutes the orientation slots.
    Under nearest-neighbor 2x enlargement the dilation-2 response equals the
    enlarged dilation-1 response. Pooling compresses the bank back to scalar
    channels for U-Net. Only the overlapping scales have the scale guarantee.
    """
    scales = (1, 2)

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=None, bias=True):
        super().__init__()
        if kernel_size % 2 != 1 or kernel_size < 1:
            raise ValueError("RSFConv2d requires an odd kernel size")
        if padding is not None and padding != kernel_size // 2:
            raise ValueError("RSFConv2d requires symmetric same-size padding")
        self.size = kernel_size
        self.register_buffer('basis', _fourier_basis(kernel_size))
        self.coefficients = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size**2))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.coefficients, a=math.sqrt(5))

    def kernel(self):
        return (self.coefficients @ self.basis).unflatten(-1, (self.size, self.size))

    def responses(self, x, scale):
        """B x 8 x C x H x W, orientations R^k followed by R^k F."""
        if x.shape[-2] != x.shape[-1]:
            raise ValueError("RSFConv2d requires square feature maps")
        if scale not in self.scales:
            raise ValueError("Unsupported RSF scale")
        kernel = self.kernel()
        bank = torch.cat([d4_transform(kernel, k, f) for f in (False, True) for k in range(4)])
        bias = self.bias.repeat(8) if self.bias is not None else None
        y = F.conv2d(x, bank, bias, dilation=scale, padding=scale*(self.size//2))
        return y.unflatten(1, (8, -1))

    def forward(self, x):
        # Nonlinear orientation pooling retains directional features that would
        # cancel if the kernels were averaged before convolution.
        responses = [self.responses(x, scale).max(1).values for scale in self.scales]
        return torch.stack(responses).mean(0)


def _conv(conv_type, in_channels, out_channels):
    return conv_type(in_channels, out_channels, kernel_size=3, padding=1)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, conv_type=nn.Conv2d):
        super().__init__()
        self.layers = nn.Sequential(
            _conv(conv_type, in_channels, out_channels), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            _conv(conv_type, out_channels, out_channels), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class RGBEncoder(nn.Module):
    """Reusable RGB encoder with a spatial feature map and pooled embedding."""

    def __init__(self, in_channels: int = 3, base_channels: int = 16,
                 depth: int = 3, equivariant: bool = False):
        super().__init__()
        if depth < 1:
            raise ValueError("encoder depth must be at least one")
        conv_type = RSFConv2d if equivariant else nn.Conv2d
        self.widths = [base_channels * (2 ** i) for i in range(depth + 1)]
        self.encoders = nn.ModuleList()
        current = in_channels
        for width in self.widths[:-1]:
            self.encoders.append(ConvBlock(current, width, conv_type))
            current = width
        self.bottleneck = ConvBlock(current, self.widths[-1], conv_type)
        self.pool = nn.MaxPool2d(2)

    def forward_features(self, x):
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        return self.bottleneck(x), skips

    def forward(self, x):
        features, _ = self.forward_features(x)
        return F.adaptive_avg_pool2d(features, 1).flatten(1)


class RGBUNet(nn.Module):
    """Compact RGB U-Net. Returns one-channel segmentation logits."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1,
                 base_channels: int = 16, depth: int = 3, equivariant: bool = False):
        super().__init__()
        if depth < 1:
            raise ValueError("U-Net depth must be at least one")
        conv_type = RSFConv2d if equivariant else nn.Conv2d
        self.encoder = RGBEncoder(in_channels, base_channels, depth, equivariant)
        self.equivariant = equivariant
        widths = self.encoder.widths
        self.decoders = nn.ModuleList()
        current = widths[-1]
        for width in reversed(widths[:-1]):
            self.decoders.append(ConvBlock(current + width, width, conv_type))
            current = width
        self.head = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        self.depth = depth

    def encoder_state_dict(self):
        """Return just the reusable encoder parameters for self-supervised transfer."""
        return self.encoder.state_dict()

    def load_encoder_state_dict(self, state, strict: bool = True):
        return self.encoder.load_state_dict(state, strict=strict)

    def decode(self, x, skips):
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = decoder(torch.cat((skip, x), dim=1))
        return x

    def forward_features(self, x):
        if self.equivariant:
            divisor = 2 ** self.depth
            if x.shape[-2] != x.shape[-1] or x.shape[-1] % divisor:
                raise ValueError(f"RSFConv U-Net needs square inputs divisible by {divisor}")
        bottom, skips = self.encoder.forward_features(x)
        return self.decode(bottom, skips)

    def forward(self, x):
        return self.head(self.forward_features(x))


class RSFConvUNet(RGBUNet):
    """RGB U-Net with D4-equivariant convolutions in every encoder/decoder block."""

    def __init__(self, in_channels: int = 3, out_channels: int = 1,
                 base_channels: int = 16, depth: int = 3):
        super().__init__(in_channels, out_channels, base_channels, depth, equivariant=True)


class WNet(nn.Module):
    """Two serial U-Nets supervised at both output stages."""

    def __init__(self, base_channels: int = 16, depth: int = 3):
        super().__init__()
        self.stage1 = RGBUNet(3, 1, base_channels, depth)
        self.stage2 = RGBUNet(4, 1, base_channels, depth)

    def forward(self, image):
        first_logits = self.stage1(image)
        second_logits = self.stage2(torch.cat((image, first_logits.sigmoid()), dim=1))
        return {"logits": second_logits, "stage1_logits": first_logits}


class SharedEncoderHeads(nn.Module):
    """Shared U-Net features with separate human-label and pseudo-label heads."""

    def __init__(self, base_channels: int = 16, depth: int = 3, two_heads: bool = True):
        super().__init__()
        self.shared = RGBUNet(3, 1, base_channels, depth)
        self.pseudo_head = nn.Conv2d(base_channels, 1, 1) if two_heads else None

    @property
    def human_head(self):
        return self.shared.head

    def forward(self, image):
        features = self.shared.forward_features(image)
        outputs = {"human_logits": self.human_head(features)}
        if self.pseudo_head is not None:
            outputs["pseudo_logits"] = self.pseudo_head(features)
        return outputs


class StructureAuxUNet(RGBUNet):
    """Manual-label segmentation head with an independent structure head."""

    def __init__(self, base_channels: int = 16, depth: int = 3, structure_channels: int = 2):
        super().__init__(3, 1, base_channels, depth)
        self.structure_head = nn.Conv2d(base_channels, structure_channels, 1)

    def forward(self, image):
        features = self.forward_features(image)
        return {"logits": self.head(features), "structure_logits": self.structure_head(features)}


def primary_logits(output):
    """Extract the manually supervised segmentation logits from any suite output."""
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):
        for key in ("human_logits", "logits", "stage1_logits"):
            if key in output:
                return output[key]
    if isinstance(output, (tuple, list)) and output:
        return output[0]
    raise TypeError("model output does not contain segmentation logits")


def transfer_encoder_weights(source: nn.Module, target: RGBUNet):
    """Load a compatible RGBEncoder or RGBUNet encoder with strict shape checks."""
    encoder = source.encoder if isinstance(source, RGBUNet) else source
    if not isinstance(encoder, RGBEncoder):
        raise TypeError("source must be RGBEncoder or RGBUNet")
    target.load_encoder_state_dict(encoder.state_dict(), strict=True)
    return {"source_type": type(source).__name__, "encoder_type": type(encoder).__name__,
            "state_keys": len(encoder.state_dict()), "strict": True}


def _single_head_model(**kwargs):
    kwargs.pop("two_heads", None)
    return SharedEncoderHeads(**kwargs, two_heads=False)


MODEL_REGISTRY = {
    "manual_baseline": RGBUNet,
    "patch_rsf": RSFConvUNet,
    "patch_unet": RGBUNet,
    "wnet_gamma": WNet,
    "wnet_no_gamma": WNet,
    "pseudo_pretrain": RGBUNet,
    "ssl_pretrain": RGBUNet,
    "dual_head": SharedEncoderHeads,
    "dual_head_single": _single_head_model,
    "style_kaggle": RGBUNet,
    "style_off": RGBUNet,
    "structure_aux": StructureAuxUNet,
    "structure_off": RGBUNet,
}


def build_method_model(name: str, **config):
    """Construct a registered suite model from a method ID and keyword config."""
    try:
        factory = MODEL_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown method model {name!r}. Available: {', '.join(sorted(MODEL_REGISTRY))}") from exc
    return factory(**config)
