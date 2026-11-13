"""Model registry. Every model maps a 1-channel image in [0, 1] to 1-channel pore logits.

Input normalisation lives inside the model (`WithNormalization`), so training, evaluation and
exported/deployed models all take raw [0, 1] images.

A name may end in "@<scale>", e.g. "MobileNetV3L-FPN@0.5": the network then runs on the input
downscaled by that factor and its logits are upsampled back (`Rescaled`), so resizing is part of
the model, its cost is measured with it, and the loss and metrics stay at native resolution.

Phase 3 modifiers follow "+": "TinyNetD-FPN+film+band20" (`parse_mods`). They use the pixel size,
passed as `scale` = (nm/px of the source image, zoom) next to the image (src/data.py):
  +band<T>  shrink each image by f = 2^round(log2(nm/px / T)), clipped to [1/4, 1], never enlarging
            (`ScaleBands`); training batches must share a band (`BandBatchSampler`)
  +film     scale and shift the decoder channels from log10(nm/px of the network input) (`FiLMDecoder`)
  +kd       distillation; changes training only (src/train.py), not the network
"""

import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from src.data import NORM_MEAN, NORM_STD, PROJECT_ROOT
from src.tiny_models import EGEUNet, UNeXt  # imported here so the code fingerprint covers them

SLIM_FPN = {"decoder_pyramid_channels": 64, "decoder_segmentation_channels": 32}

# name: (architecture, encoder, decoder settings, encoder weights). timm encoders ("tu-") name their
# pretrained-weight tag explicitly, so a timm update cannot silently change the starting weights.
SMP_MODELS = {
    # Phase 1 heavy baselines
    "FPN-R50": (smp.FPN, "resnet50", {}, "imagenet"),
    "DeepLabV3Plus-R50": (smp.DeepLabV3Plus, "resnet50", {}, "imagenet"),
    "UNet-R50": (smp.Unet, "resnet50", {}, "imagenet"),
    # Phase 2: mobile CNN encoders + slim FPN
    "MobileNetV3S050-FPN": (smp.FPN, "tu-mobilenetv3_small_050.lamb_in1k", SLIM_FPN, "imagenet"),
    "MobileNetV3S075-FPN": (smp.FPN, "tu-mobilenetv3_small_075.lamb_in1k", SLIM_FPN, "imagenet"),
    "MobileNetV3S100-FPN": (smp.FPN, "tu-mobilenetv3_small_100.lamb_in1k", SLIM_FPN, "imagenet"),
    "TinyNetD-FPN": (smp.FPN, "tu-tinynet_d.in1k", SLIM_FPN, "imagenet"),
    "MobileNetV3L-FPN": (smp.FPN, "tu-mobilenetv3_large_100.ra_in1k", SLIM_FPN, "imagenet"),
    "EfficientNetB0-FPN": (smp.FPN, "efficientnet-b0", SLIM_FPN, "imagenet"),
    "MobileOneS0-FPN": (smp.FPN, "tu-mobileone_s0.apple_in1k", SLIM_FPN, "imagenet"),
    # Phase 2: mobile hybrid CNN-transformer encoders + slim FPN
    "MobileViTXXS-FPN": (smp.FPN, "tu-mobilevit_xxs.cvnets_in1k", SLIM_FPN, "imagenet"),
    "MobileViTXS-FPN": (smp.FPN, "tu-mobilevit_xs.cvnets_in1k", SLIM_FPN, "imagenet"),
    "MobileViTS-FPN": (smp.FPN, "tu-mobilevit_s.cvnets_in1k", SLIM_FPN, "imagenet"),
    "MobileViTv2-050-FPN": (smp.FPN, "tu-mobilevitv2_050.cvnets_in1k", SLIM_FPN, "imagenet"),
    "MobileViTv2-075-FPN": (smp.FPN, "tu-mobilevitv2_075.cvnets_in1k", SLIM_FPN, "imagenet"),
    # Phase 2: efficient transformer
    "SegFormer-B0": (smp.Segformer, "mit_b0", {}, "imagenet"),
    # Phase 2: decoder width and type, on one encoder
    "MobileNetV3L-FPN128": (smp.FPN, "tu-mobilenetv3_large_100.ra_in1k",
                            {"decoder_pyramid_channels": 128, "decoder_segmentation_channels": 64}, "imagenet"),
    "MobileNetV3L-FPN256": (smp.FPN, "tu-mobilenetv3_large_100.ra_in1k", {}, "imagenet"),  # smp default 256/128
    "MobileNetV3L-UNet": (smp.Unet, "tu-mobilenetv3_large_100.ra_in1k", {"decoder_channels": (64, 32, 24, 16, 8)}, "imagenet"),
    # Phase 2: pretraining source, on one encoder
    "EfficientNetB0-FPN-MicroNet": (smp.FPN, "efficientnet-b0", SLIM_FPN, "micronet"),
    "EfficientNetB0-FPN-scratch": (smp.FPN, "efficientnet-b0", SLIM_FPN, None),
}
MONAI_WIDTHS = {"MONAI-UNet": 16, "MONAI-UNet-w4": 4, "MONAI-UNet-w8": 8, "MONAI-UNet-w32": 32}
OTHER_MODELS = ["LRASPP-MobileNetV3L", "UNeXt", "UNeXt-S", "EGE-UNet"]
MODELS = [*SMP_MODELS, *MONAI_WIDTHS, *OTHER_MODELS]
PHASE1_MODELS = ["FPN-R50", "DeepLabV3Plus-R50", "UNet-R50", "MONAI-UNet"]
PHASE2_MODELS = [m for m in MODELS if m not in PHASE1_MODELS]

# MicroNet (Stuckner et al., npj Comput. Mater. 2022): EfficientNet-B0 pretrained on ImageNet, then on
# >100,000 micrographs. MIT license, github.com/nasa/pretrained-microscopy-models.
MICRONET_URL = ("https://nasa-public-data.s3.amazonaws.com/microscopy_segmentation_models/"
                "efficientnet-b0_pretrained_imagenet-microscopynet_v1.0.pth.tar")
MICRONET_PATH = PROJECT_ROOT / "checkpoints" / "pretrained" / MICRONET_URL.rsplit("/", 1)[1]
MICRONET_SHA256 = "a23a69fdaede7bf6e43567813e043cf77d5153c3e8ef890f902a511a3d33c7dd"


def takes_scale(net: torch.nn.Module) -> bool:
    return getattr(net, "takes_scale", False)


def call(net: torch.nn.Module, x: torch.Tensor, scale: torch.Tensor | None):
    """Runs `net`, passing the pixel size only to networks that use it."""
    return net(x, scale) if takes_scale(net) else net(x)


class WithNormalization(torch.nn.Module):
    def __init__(self, net: torch.nn.Module, mean: float = NORM_MEAN, std: float = NORM_STD):
        super().__init__()
        self.net, self.mean, self.std = net, mean, std
        self.takes_scale = takes_scale(net)

    def forward(self, x, scale=None):
        return call(self.net, (x - self.mean) / self.std, scale)


def resample_and_run(net, x, scale, factor: float, multiple: int):
    """Runs `net` on x downscaled by `factor` (area averaging), reflect-padded at the bottom and right
    to a multiple of `multiple`, and returns its logits cropped and upsampled back to x's size. The
    zoom in `scale` is multiplied by `factor`, so the network is told the pixel size it really sees."""
    if factor == 1.0 and x.shape[-2] % multiple == 0 and x.shape[-1] % multiple == 0:
        return call(net, x, scale)
    small = x if factor == 1.0 else F.interpolate(x, scale_factor=factor, mode="area")
    h, w = small.shape[-2:]
    pad_h, pad_w = -h % multiple, -w % multiple
    if pad_h or pad_w:
        small = F.pad(small, (0, pad_w, 0, pad_h), mode="reflect")
    if scale is not None:
        scale = torch.stack([scale[:, 0], scale[:, 1] * factor], dim=1)
    logits = call(net, small, scale)[..., :h, :w]
    if logits.shape[-2:] == x.shape[-2:]:
        return logits
    return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


class Rescaled(torch.nn.Module):
    """Runs `net` on the input downscaled by `scale` (area averaging) and upsamples its logits back.

    The small image is reflect-padded at the bottom and right to a multiple of `multiple` and the
    logits are cropped back, because some encoders (MobileViTv2) need even feature maps at 1/32.
    This only pads whole 1280x896 images at 1/4 scale (224 rows -> 256); tiles never need it.
    """

    def __init__(self, net: torch.nn.Module, scale: float, multiple: int = 64):
        super().__init__()
        self.net, self.scale, self.multiple = net, scale, multiple
        self.takes_scale = takes_scale(net)

    def forward(self, x, scale=None):
        return resample_and_run(self.net, x, scale, self.scale, self.multiple)


def band_factor(nm_per_px: torch.Tensor, target_nm: float, max_shrink: float = 4.0) -> torch.Tensor:
    """Shrink factor 2^round(log2(nm/px / target)), clipped to [1/max_shrink, 1]: images with finer
    pixels than the target are shrunk by a power of two, coarser ones are never enlarged."""
    return (2.0 ** torch.round(torch.log2(nm_per_px / target_nm))).clamp(1 / max_shrink, 1.0)


class ScaleBands(torch.nn.Module):
    """Runs `net` on each image shrunk by its `band_factor` and upsamples the logits back. Items of
    a batch are grouped by band, so training batches should share one (`BandBatchSampler`). The band
    comes from the source image's pixel size, so scale jitter stays an augmentation around it."""

    takes_scale = True

    def __init__(self, net: torch.nn.Module, target_nm: float, max_shrink: float = 4.0, multiple: int = 32):
        super().__init__()
        self.net, self.target_nm, self.max_shrink, self.multiple = net, target_nm, max_shrink, multiple

    def forward(self, x, scale):
        factors = band_factor(scale[:, 0], self.target_nm, self.max_shrink)
        out = None
        for factor in torch.unique(factors).tolist():
            index = (factors == factor).nonzero(as_tuple=True)[0]
            logits = resample_and_run(self.net, x[index], scale[index], factor, self.multiple)
            if out is None:
                out = logits.new_empty((x.shape[0], *logits.shape[1:]))
            out[index] = logits
        return out


class FiLMDecoder(torch.nn.Module):
    """An smp encoder-decoder whose decoder output is scaled and shifted per channel from the pixel
    size of the network's input: z = log10(nm/px) - 1 -> MLP 1-16-2C. The last layer starts at zero,
    so training starts from the unconditioned network."""

    takes_scale = True

    def __init__(self, net: torch.nn.Module, hidden: int = 16):
        super().__init__()
        channels = net.segmentation_head[0].in_channels
        self.net = net
        self.film = torch.nn.Sequential(torch.nn.Linear(1, hidden), torch.nn.SiLU(),
                                        torch.nn.Linear(hidden, 2 * channels))
        torch.nn.init.zeros_(self.film[-1].weight)
        torch.nn.init.zeros_(self.film[-1].bias)

    def forward(self, x, scale):
        z = torch.log10(scale[:, 0] / scale[:, 1]) - 1
        gamma, beta = self.film(z[:, None].float()).chunk(2, dim=1)
        decoded = self.net.decoder(self.net.encoder(x))
        decoded = decoded * (1 + gamma[..., None, None]) + beta[..., None, None]
        return self.net.segmentation_head(decoded)


class OutputOf(torch.nn.Module):
    """Takes one entry of a model that returns a dict (torchvision segmentation models)."""

    def __init__(self, net: torch.nn.Module, key: str = "out"):
        super().__init__()
        self.net, self.key = net, key

    def forward(self, x):
        return self.net(x)[self.key]


def single_channel(conv: torch.nn.Conv2d) -> torch.nn.Conv2d:
    """The same convolution for 1-channel input, summing the RGB weights (as smp does)."""
    new = torch.nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, conv.dilation,
                          conv.groups, conv.bias is not None)
    with torch.no_grad():
        new.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
        if conv.bias is not None:
            new.bias.copy_(conv.bias)
    return new


def load_micronet(encoder: torch.nn.Module, in_channels: int):
    if not MICRONET_PATH.exists():
        MICRONET_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(MICRONET_URL, str(MICRONET_PATH), hash_prefix=MICRONET_SHA256[:12])
    state = torch.load(MICRONET_PATH, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if not k.startswith("_fc.")}  # ImageNet/MicroNet classifier head
    if in_channels == 1:
        state["_conv_stem.weight"] = state["_conv_stem.weight"].sum(dim=1, keepdim=True)
    encoder.load_state_dict(state)  # strict: every encoder weight must come from MicroNet


def parse_mods(name: str) -> tuple[str, list[str]]:
    """'TinyNetD-FPN@0.5+film+kd' -> ('TinyNetD-FPN@0.5', ['film', 'kd'])."""
    core, *mods = name.split("+")
    return core, mods


def parse_name(name: str) -> tuple[str, float]:
    base, _, scale = parse_mods(name)[0].partition("@")
    return base, float(scale) if scale else 1.0


def band_target(name: str) -> float | None:
    """T of a '+band<T>' modifier, or None."""
    bands = [float(m.removeprefix("band")) for m in parse_mods(name)[1] if m.startswith("band")]
    return bands[0] if bands else None


def build_model(name: str, in_channels: int = 1, pretrained: bool = True, normalize: bool = True) -> torch.nn.Module:
    base, scale = parse_name(name)
    mods = parse_mods(name)[1]
    unknown = [m for m in mods if m not in ("film", "kd") and not m.startswith("band")]
    if unknown or ("film" in mods and base not in SMP_MODELS):
        raise KeyError(f"unsupported modifiers {mods} for {base!r}")
    if base in MONAI_WIDTHS:  # "MONAI-UNet" is the network behind the baseline paper's "UNet" (1.6 M params)
        from monai.networks.nets import UNet  # imported lazily: MONAI pulls in TensorFlow
        w = MONAI_WIDTHS[base]
        net = UNet(spatial_dims=2, in_channels=in_channels, out_channels=1, channels=tuple(w * 2**i for i in range(5)),
                   strides=(2, 2, 2, 2), num_res_units=2)
    elif base in SMP_MODELS:
        arch, encoder, decoder, weights = SMP_MODELS[base]
        net = arch(encoder_name=encoder, encoder_weights=weights if pretrained and weights != "micronet" else None,
                   in_channels=in_channels, classes=1, **decoder)
        if pretrained and weights == "micronet":
            load_micronet(net.encoder, in_channels)
    elif base == "LRASPP-MobileNetV3L":
        from torchvision.models import MobileNet_V3_Large_Weights
        from torchvision.models.segmentation import lraspp_mobilenet_v3_large
        net = lraspp_mobilenet_v3_large(weights=None, num_classes=1,
                                        weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None)
        if in_channels == 1:
            net.backbone["0"][0] = single_channel(net.backbone["0"][0])
        net = OutputOf(net)
    elif base in ("UNeXt", "UNeXt-S"):
        net = UNeXt(in_channels) if base == "UNeXt" else UNeXt(in_channels, convs=(8, 16, 32), tokens=(64, 128))
    elif base == "EGE-UNet":
        net = EGEUNet(in_channels)
    else:
        raise KeyError(f"unknown model {name!r}; available: {MODELS}")
    if "film" in mods:
        net = FiLMDecoder(net)
    if band_target(name) is not None:
        if scale != 1.0:
            raise KeyError(f"{name!r}: '@' and '+band' both set the input scale")
        net = ScaleBands(net, band_target(name))
    if scale != 1.0:
        net = Rescaled(net, scale)
    return WithNormalization(net) if normalize else net
