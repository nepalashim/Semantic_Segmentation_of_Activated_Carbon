"""Model registry. Every model maps a 1-channel image in [0, 1] to 1-channel pore logits.

Input normalisation lives inside the model (`WithNormalization`), so training, evaluation and
exported/deployed models all take raw [0, 1] images.

A name may end in "@<scale>", e.g. "MobileNetV3L-FPN@0.5": the network then runs on the input
downscaled by that factor and its logits are upsampled back (`Rescaled`), so resizing is part of
the model, its cost is measured with it, and the loss and metrics stay at native resolution.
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


class WithNormalization(torch.nn.Module):
    def __init__(self, net: torch.nn.Module, mean: float = NORM_MEAN, std: float = NORM_STD):
        super().__init__()
        self.net, self.mean, self.std = net, mean, std

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


class Rescaled(torch.nn.Module):
    """Runs `net` on the input downscaled by `scale` (area averaging) and upsamples its logits back.

    The small image is reflect-padded at the bottom and right to a multiple of `multiple` and the
    logits are cropped back, because some encoders (MobileViTv2) need even feature maps at 1/32.
    This only pads whole 1280x896 images at 1/4 scale (224 rows -> 256); tiles never need it.
    """

    def __init__(self, net: torch.nn.Module, scale: float, multiple: int = 64):
        super().__init__()
        self.net, self.scale, self.multiple = net, scale, multiple

    def forward(self, x):
        small = F.interpolate(x, scale_factor=self.scale, mode="area")
        h, w = small.shape[-2:]
        pad_h, pad_w = -h % self.multiple, -w % self.multiple
        if pad_h or pad_w:
            small = F.pad(small, (0, pad_w, 0, pad_h), mode="reflect")
        logits = self.net(small)[..., :h, :w]
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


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


def parse_name(name: str) -> tuple[str, float]:
    base, _, scale = name.partition("@")
    return base, float(scale) if scale else 1.0


def build_model(name: str, in_channels: int = 1, pretrained: bool = True, normalize: bool = True) -> torch.nn.Module:
    base, scale = parse_name(name)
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
    if scale != 1.0:
        net = Rescaled(net, scale)
    return WithNormalization(net) if normalize else net
