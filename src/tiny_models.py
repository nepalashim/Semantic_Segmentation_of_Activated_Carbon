"""Purpose-built tiny segmenters, adapted from their official code for 1-channel input and logit output.

UNeXt (Valanarasu & Patel, MICCAI 2022): github.com/jeya-maria-jose/UNeXt-pytorch, archs.py.
    Copyright (c) 2022 Jeya Maria Jose, MIT License.
    Changes: `in_channels` instead of a hard-coded 3; unused arguments, imports and attention
    settings removed; the full and small (UNext_S) variants share one class.

EGE-UNet (Ruan et al., MICCAI 2023): github.com/JCruan519/EGE-UNet, models/egeunet.py.
    Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
    Changes: returns logits instead of sigmoid probabilities; the deep-supervision side outputs
    still guide the group aggregation bridges, but they are not upsampled or returned, because
    every model here is trained with the same single loss on its final output; `in_channels`
    argument; unused imports removed.

MALUNet, also listed in the research plan, is left out: its repository has no license. EGE-UNet is
its successor from the same authors.
"""

import math

import torch
import torch.nn.functional as F
from timm.layers import trunc_normal_
from torch import nn


def _init_weights(m):
    """Initialization used by both official implementations."""
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)
    elif isinstance(m, nn.Conv1d):
        m.weight.data.normal_(0, math.sqrt(2.0 / (m.kernel_size[0] * m.out_channels)))
    elif isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
        m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            m.bias.data.zero_()


# ---------------------------------------------------------------- UNeXt

class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, h, w):
        b, _, c = x.shape
        return self.dwconv(x.transpose(1, 2).view(b, c, h, w)).flatten(2).transpose(1, 2)


class ShiftMLP(nn.Module):
    """Tokenized MLP with channel groups shifted along height (before fc1) and width (before fc2)."""

    def __init__(self, dim, shift_size=5):
        super().__init__()
        self.fc1, self.dwconv, self.act, self.fc2 = nn.Linear(dim, dim), DWConv(dim), nn.GELU(), nn.Linear(dim, dim)
        self.shift_size, self.pad = shift_size, shift_size // 2
        self.apply(_init_weights)

    def shift(self, x, h, w, axis):
        b, _, c = x.shape
        xn = F.pad(x.transpose(1, 2).view(b, c, h, w), (self.pad,) * 4, "constant", 0)
        shifted = [torch.roll(chunk, s, axis) for chunk, s in zip(torch.chunk(xn, self.shift_size, 1), range(-self.pad, self.pad + 1))]
        xs = torch.narrow(torch.narrow(torch.cat(shifted, 1), 2, self.pad, h), 3, self.pad, w)
        return xs.reshape(b, c, h * w).transpose(1, 2)

    def forward(self, x, h, w):
        x = self.act(self.dwconv(self.fc1(self.shift(x, h, w, 2)), h, w))
        return self.fc2(self.shift(x, h, w, 3))


class ShiftedBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm2, self.mlp = nn.LayerNorm(dim), ShiftMLP(dim)
        self.apply(_init_weights)

    def forward(self, x, h, w):
        return x + self.mlp(self.norm2(x), h, w)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_chans, embed_dim, patch_size=3, stride=2):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, patch_size, stride, padding=patch_size // 2)
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(_init_weights)

    def forward(self, x):
        x = self.proj(x)
        _, _, h, w = x.shape
        return self.norm(x.flatten(2).transpose(1, 2)), h, w


class UNeXt(nn.Module):
    """Three conv stages, two tokenized-MLP stages; input height and width divisible by 32.

    convs=(16, 32, 128), tokens=(160, 256) is the official UNeXt; (8, 16, 32), (64, 128) is UNext_S.
    """

    def __init__(self, in_channels=1, num_classes=1, convs=(16, 32, 128), tokens=(160, 256)):
        super().__init__()
        c1, c2, c3 = convs
        e1, e2 = tokens
        self.encoder1, self.encoder2, self.encoder3 = nn.Conv2d(in_channels, c1, 3, 1, 1), nn.Conv2d(c1, c2, 3, 1, 1), nn.Conv2d(c2, c3, 3, 1, 1)
        self.ebn1, self.ebn2, self.ebn3 = nn.BatchNorm2d(c1), nn.BatchNorm2d(c2), nn.BatchNorm2d(c3)
        self.patch_embed3, self.patch_embed4 = OverlapPatchEmbed(c3, e1), OverlapPatchEmbed(e1, e2)
        self.block1, self.block2 = ShiftedBlock(e1), ShiftedBlock(e2)
        self.norm3, self.norm4 = nn.LayerNorm(e1), nn.LayerNorm(e2)
        self.dblock1, self.dblock2 = ShiftedBlock(e1), ShiftedBlock(c3)
        self.dnorm3, self.dnorm4 = nn.LayerNorm(e1), nn.LayerNorm(c3)
        self.decoder1, self.decoder2 = nn.Conv2d(e2, e1, 3, 1, 1), nn.Conv2d(e1, c3, 3, 1, 1)
        self.decoder3, self.decoder4, self.decoder5 = nn.Conv2d(c3, c2, 3, 1, 1), nn.Conv2d(c2, c1, 3, 1, 1), nn.Conv2d(c1, c1, 3, 1, 1)
        self.dbn1, self.dbn2, self.dbn3, self.dbn4 = nn.BatchNorm2d(e1), nn.BatchNorm2d(c3), nn.BatchNorm2d(c2), nn.BatchNorm2d(c1)
        self.final = nn.Conv2d(c1, num_classes, 1)

    @staticmethod
    def tokens_to_map(x, h, w):
        return x.reshape(x.shape[0], h, w, -1).permute(0, 3, 1, 2).contiguous()

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2, mode="bilinear")

    def forward(self, x):
        t1 = out = F.relu(F.max_pool2d(self.ebn1(self.encoder1(x)), 2, 2))
        t2 = out = F.relu(F.max_pool2d(self.ebn2(self.encoder2(out)), 2, 2))
        t3 = out = F.relu(F.max_pool2d(self.ebn3(self.encoder3(out)), 2, 2))
        out, h, w = self.patch_embed3(out)
        t4 = out = self.tokens_to_map(self.norm3(self.block1(out, h, w)), h, w)
        out, h, w = self.patch_embed4(out)
        out = self.tokens_to_map(self.norm4(self.block2(out, h, w)), h, w)

        out = F.relu(self.up(self.dbn1(self.decoder1(out)))) + t4
        _, _, h, w = out.shape
        out = self.tokens_to_map(self.dnorm3(self.dblock1(out.flatten(2).transpose(1, 2), h, w)), h, w)
        out = F.relu(self.up(self.dbn2(self.decoder2(out)))) + t3
        _, _, h, w = out.shape
        out = self.tokens_to_map(self.dnorm4(self.dblock2(out.flatten(2).transpose(1, 2), h, w)), h, w)
        out = F.relu(self.up(self.dbn3(self.decoder3(out)))) + t2
        out = F.relu(self.up(self.dbn4(self.decoder4(out)))) + t1
        out = F.relu(self.up(self.decoder5(out)))
        return self.final(out)


# ---------------------------------------------------------------- EGE-UNet

class LayerNorm2d(nn.Module):
    """Channels-first LayerNorm (from ConvNeXt), as in EGE-UNet."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight, self.bias, self.eps = nn.Parameter(torch.ones(channels)), nn.Parameter(torch.zeros(channels)), eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        return self.weight[:, None, None] * (x - u) / torch.sqrt(s + self.eps) + self.bias[:, None, None]


class GroupAggregationBridge(nn.Module):
    """Fuses a deeper and a shallower feature map in 4 dilated groups, each guided by a mask prediction."""

    def __init__(self, dim_xh, dim_xl, dilations=(1, 2, 5, 7)):
        super().__init__()
        self.pre_project = nn.Conv2d(dim_xh, dim_xl, 1)
        g = dim_xl // 2 + 1
        self.groups = nn.ModuleList(nn.Sequential(LayerNorm2d(g), nn.Conv2d(g, g, 3, padding=d, dilation=d, groups=g))
                                    for d in dilations)
        self.tail_conv = nn.Sequential(LayerNorm2d(dim_xl * 2 + 4), nn.Conv2d(dim_xl * 2 + 4, dim_xl, 1))

    def forward(self, xh, xl, mask):
        xh = F.interpolate(self.pre_project(xh), size=xl.shape[2:], mode="bilinear", align_corners=True)
        parts = zip(torch.chunk(xh, 4, dim=1), torch.chunk(xl, 4, dim=1))
        return self.tail_conv(torch.cat([g(torch.cat((h, l, mask), dim=1)) for g, (h, l) in zip(self.groups, parts)], dim=1))


class GroupedHadamardAttention(nn.Module):
    """Grouped multi-axis Hadamard product attention (GHPA): learned xy, zx and zy maps plus a depthwise branch."""

    def __init__(self, dim_in, dim_out, x=8, y=8):
        super().__init__()
        c = dim_in // 4
        self.params_xy = nn.Parameter(torch.ones(1, c, x, y))
        self.conv_xy = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c), nn.GELU(), nn.Conv2d(c, c, 1))
        self.params_zx = nn.Parameter(torch.ones(1, 1, c, x))
        self.conv_zx = nn.Sequential(nn.Conv1d(c, c, 3, padding=1, groups=c), nn.GELU(), nn.Conv1d(c, c, 1))
        self.params_zy = nn.Parameter(torch.ones(1, 1, c, y))
        self.conv_zy = nn.Sequential(nn.Conv1d(c, c, 3, padding=1, groups=c), nn.GELU(), nn.Conv1d(c, c, 1))
        self.dw = nn.Sequential(nn.Conv2d(c, c, 1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1, groups=c))
        self.norm1, self.norm2 = LayerNorm2d(dim_in), LayerNorm2d(dim_in)
        self.ldw = nn.Sequential(nn.Conv2d(dim_in, dim_in, 3, padding=1, groups=dim_in), nn.GELU(), nn.Conv2d(dim_in, dim_out, 1))

    def forward(self, x):
        x1, x2, x3, x4 = torch.chunk(self.norm1(x), 4, dim=1)
        resize = lambda p, size: F.interpolate(p, size=size, mode="bilinear", align_corners=True)
        x1 = x1 * self.conv_xy(resize(self.params_xy, x1.shape[2:4]))
        x2 = x2.permute(0, 3, 1, 2)
        x2 = (x2 * self.conv_zx(resize(self.params_zx, x2.shape[2:4]).squeeze(0)).unsqueeze(0)).permute(0, 2, 3, 1)
        x3 = x3.permute(0, 2, 1, 3)
        x3 = (x3 * self.conv_zy(resize(self.params_zy, x3.shape[2:4]).squeeze(0)).unsqueeze(0)).permute(0, 2, 1, 3)
        return self.ldw(self.norm2(torch.cat([x1, x2, x3, self.dw(x4)], dim=1)))


class EGEUNet(nn.Module):
    """About 50 k parameters; input height and width divisible by 32."""

    def __init__(self, in_channels=1, num_classes=1, c=(8, 16, 24, 32, 48, 64)):
        super().__init__()
        self.encoders = nn.ModuleList([nn.Conv2d(in_channels, c[0], 3, padding=1), nn.Conv2d(c[0], c[1], 3, padding=1),
                                       nn.Conv2d(c[1], c[2], 3, padding=1), GroupedHadamardAttention(c[2], c[3]),
                                       GroupedHadamardAttention(c[3], c[4]), GroupedHadamardAttention(c[4], c[5])])
        self.ebn = nn.ModuleList(nn.GroupNorm(4, c[i]) for i in range(5))
        self.bridges = nn.ModuleList(GroupAggregationBridge(c[i + 1], c[i]) for i in range(5))  # GAB1..GAB5
        self.side = nn.ModuleList(nn.Conv2d(c[i], 1, 1) for i in range(5))  # gt_conv5..gt_conv1 of the original
        self.decoders = nn.ModuleList([GroupedHadamardAttention(c[5], c[4]), GroupedHadamardAttention(c[4], c[3]),
                                       GroupedHadamardAttention(c[3], c[2]), nn.Conv2d(c[2], c[1], 3, padding=1),
                                       nn.Conv2d(c[1], c[0], 3, padding=1)])
        self.dbn = nn.ModuleList(nn.GroupNorm(4, c[i]) for i in (4, 3, 2, 1, 0))
        self.final = nn.Conv2d(c[0], num_classes, 1)
        self.apply(_init_weights)

    def forward(self, x):
        skips, out = [], x
        for encoder, norm in zip(self.encoders[:5], self.ebn):
            out = F.gelu(F.max_pool2d(norm(encoder(out)), 2, 2))
            skips.append(out)  # t1..t5 at 1/2..1/32
        deeper = out = F.gelu(self.encoders[5](out))  # t6
        for level, (decoder, norm) in enumerate(zip(self.decoders, self.dbn)):
            i = 4 - level  # skip index: t5, t4, t3, t2, t1
            out = decoder(out)
            out = F.gelu(norm(out) if level == 0 else F.interpolate(norm(out), scale_factor=2, mode="bilinear", align_corners=True))
            bridged = self.bridges[i](deeper, skips[i], self.side[i](out))
            out, deeper = out + bridged, bridged
        return F.interpolate(self.final(out), scale_factor=2, mode="bilinear", align_corners=True)
