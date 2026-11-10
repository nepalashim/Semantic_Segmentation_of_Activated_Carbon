"""Model registry. Every model maps a 1-channel image in [0, 1] to 1-channel pore logits.

Input normalisation lives inside the model (`WithNormalization`), so training, evaluation and
exported/deployed models all take raw [0, 1] images.
"""

import segmentation_models_pytorch as smp
import torch

from src.data import NORM_MEAN, NORM_STD

SMP_MODELS = {
    "FPN-R50": (smp.FPN, "resnet50"),
    "DeepLabV3Plus-R50": (smp.DeepLabV3Plus, "resnet50"),
    "UNet-R50": (smp.Unet, "resnet50"),
}
MODELS = [*SMP_MODELS, "MONAI-UNet"]


class WithNormalization(torch.nn.Module):
    def __init__(self, net: torch.nn.Module, mean: float = NORM_MEAN, std: float = NORM_STD):
        super().__init__()
        self.net, self.mean, self.std = net, mean, std

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def build_model(name: str, in_channels: int = 1, pretrained: bool = True, normalize: bool = True) -> torch.nn.Module:
    if name == "MONAI-UNet":  # the network behind the baseline paper's "UNet" (1.6 M params)
        from monai.networks.nets import UNet  # imported lazily: MONAI pulls in TensorFlow
        net = UNet(spatial_dims=2, in_channels=in_channels, out_channels=1, channels=(16, 32, 64, 128, 256),
                   strides=(2, 2, 2, 2), num_res_units=2)
    elif name in SMP_MODELS:
        arch, encoder = SMP_MODELS[name]
        net = arch(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                   in_channels=in_channels, classes=1)
    else:
        raise KeyError(f"unknown model {name!r}; available: {MODELS}")
    return WithNormalization(net) if normalize else net
