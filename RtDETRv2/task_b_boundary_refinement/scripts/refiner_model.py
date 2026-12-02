from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(self.pool(x))
        return x * scale


class ResidualConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_se: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )
        self.se = SEBlock(out_ch) if use_se else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = self.act(out + residual)
        return out


class AttentionGate(nn.Module):
    def __init__(self, skip_ch: int, gate_ch: int):
        super().__init__()
        inter_ch = max(8, min(skip_ch, gate_ch) // 2)
        self.theta = nn.Conv2d(skip_ch, inter_ch, kernel_size=1, bias=False)
        self.phi = nn.Conv2d(gate_ch, inter_ch, kernel_size=1, bias=False)
        self.psi = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_ch, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        attn = self.psi(self.theta(skip) + self.phi(gate))
        return skip * attn


class SkipIdentity(nn.Module):
    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return skip


class UNetRefiner(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: list[int],
        block_type: str = "plain",
        use_se: bool = False,
        use_skip_attention: bool = False,
    ):
        super().__init__()
        if len(channels) < 3:
            raise ValueError("channels must contain at least 3 stages")

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        block_cls = ConvBlock if block_type == "plain" else ResidualConvBlock

        encoders = []
        prev_ch = in_channels
        for ch in channels:
            if block_cls is ConvBlock:
                encoders.append(block_cls(prev_ch, ch))
            else:
                encoders.append(block_cls(prev_ch, ch, use_se=use_se))
            prev_ch = ch
        self.encoders = nn.ModuleList(encoders)

        bottleneck_ch = channels[-1] * 2
        if block_cls is ConvBlock:
            self.bottleneck = block_cls(channels[-1], bottleneck_ch)
        else:
            self.bottleneck = block_cls(channels[-1], bottleneck_ch, use_se=use_se)

        self.upconvs = nn.ModuleList()
        self.attentions = nn.ModuleList()
        self.decoders = nn.ModuleList()

        decoder_in = bottleneck_ch
        for ch in reversed(channels):
            self.upconvs.append(nn.ConvTranspose2d(decoder_in, ch, kernel_size=2, stride=2))
            self.attentions.append(AttentionGate(ch, ch) if use_skip_attention else SkipIdentity())
            if block_cls is ConvBlock:
                self.decoders.append(block_cls(ch + ch, ch))
            else:
                self.decoders.append(block_cls(ch + ch, ch, use_se=use_se))
            decoder_in = ch

        self.head = nn.Conv2d(channels[0], 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        out = x
        for idx, encoder in enumerate(self.encoders):
            out = encoder(out)
            skips.append(out)
            if idx != len(self.encoders) - 1:
                out = self.pool(out)

        out = self.bottleneck(self.pool(skips[-1]))

        for up, attn, decoder, skip in zip(self.upconvs, self.attentions, self.decoders, reversed(skips)):
            out = up(out)
            if out.shape[-2:] != skip.shape[-2:]:
                out = F.interpolate(out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            skip = attn(skip, out)
            out = torch.cat([out, skip], dim=1)
            out = decoder(out)
        return self.head(out)


class TinyUNetRefiner(UNetRefiner):
    def __init__(self, in_channels: int = 5, base_channels: int = 32):
        super().__init__(
            in_channels=in_channels,
            channels=[base_channels, base_channels * 2, base_channels * 4],
            block_type="plain",
            use_se=False,
            use_skip_attention=False,
        )


def resolve_refiner_variant(model_variant: str | None) -> str:
    variant = str(model_variant or "v1").lower()
    aliases = {
        "tiny": "v1",
        "tiny_unet": "v1",
        "small": "v1",
        "v1": "v1",
        "mid": "v2",
        "mid_unet": "v2",
        "v2": "v2",
        "mid_attn": "v3",
        "attn": "v3",
        "v3": "v3",
    }
    if variant not in aliases:
        raise ValueError(f"unsupported refiner model variant: {model_variant}")
    return aliases[variant]


def default_base_channels_for_variant(model_variant: str) -> int:
    variant = resolve_refiner_variant(model_variant)
    if variant == "v1":
        return 32
    if variant == "v2":
        return 48
    return 48


def build_refiner_model(model_variant: str = "v1", in_channels: int = 5, base_channels: int | None = None) -> nn.Module:
    variant = resolve_refiner_variant(model_variant)
    channels = int(base_channels) if base_channels is not None and int(base_channels) > 0 else default_base_channels_for_variant(variant)
    if variant == "v1":
        return TinyUNetRefiner(in_channels=in_channels, base_channels=channels)
    if variant == "v2":
        return UNetRefiner(
            in_channels=in_channels,
            channels=[channels, channels * 2, channels * 4, channels * 8],
            block_type="residual",
            use_se=False,
            use_skip_attention=False,
        )
    return UNetRefiner(
        in_channels=in_channels,
        channels=[channels, channels * 2, channels * 4, channels * 8],
        block_type="residual",
        use_se=True,
        use_skip_attention=True,
    )


def dice_loss_from_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    probs = probs.reshape(probs.size(0), -1)
    targets = targets.reshape(targets.size(0), -1)
    inter = (probs * targets).sum(dim=1)
    denom = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, bce_weight: float = 0.5, dice_weight: float = 0.5) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    dice = dice_loss_from_logits(logits, targets)
    return float(bce_weight) * bce + float(dice_weight) * dice


def compute_mask_iou_from_logits(logits: torch.Tensor, targets: torch.Tensor, prob_thr: float = 0.5, eps: float = 1e-6) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs >= float(prob_thr)).float()
    targets = (targets >= 0.5).float()
    inter = (preds * targets).sum(dim=(1, 2, 3))
    union = ((preds + targets) > 0).float().sum(dim=(1, 2, 3))
    iou = (inter + eps) / (union + eps)
    return float(iou.mean().item())
