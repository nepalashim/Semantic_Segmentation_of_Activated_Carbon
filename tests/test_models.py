import torch

from src.models import Rescaled, build_model, parse_name, single_channel
from src.summarize_phase2 import family, pareto, seed_set, shortlist
from src.tiny_models import EGEUNet, UNeXt


def test_parse_name():
    assert parse_name("MobileNetV3L-FPN") == ("MobileNetV3L-FPN", 1.0)
    assert parse_name("MobileNetV3L-FPN@0.25") == ("MobileNetV3L-FPN", 0.25)


def test_rescaled_runs_small_and_returns_full_size():
    seen = []

    class Probe(torch.nn.Module):
        def forward(self, x):
            seen.append(tuple(x.shape))
            return x.mean(dim=1, keepdim=True)

    out = Rescaled(Probe(), 0.25, multiple=8)(torch.rand(2, 1, 64, 96))
    assert seen == [(2, 1, 16, 24)] and out.shape == (2, 1, 64, 96)  # already a multiple of 8: no padding


def test_rescaled_pads_to_a_multiple_and_crops_back():
    seen = []

    class Probe(torch.nn.Module):
        def forward(self, x):
            seen.append(tuple(x.shape))
            return x

    x = torch.rand(1, 1, 896, 1280)
    out = Rescaled(Probe(), 0.25)(x)
    assert seen == [(1, 1, 256, 320)] and out.shape == x.shape
    # cropping keeps the real image: identity network gives back the downscaled-upscaled input
    small = torch.nn.functional.interpolate(x, scale_factor=0.25, mode="area")
    expected = torch.nn.functional.interpolate(small, size=x.shape[-2:], mode="bilinear", align_corners=False)
    assert torch.allclose(out, expected)


def test_single_channel_conv_matches_rgb_conv_on_gray_input():
    conv = torch.nn.Conv2d(3, 4, 3, padding=1)
    gray = torch.rand(1, 1, 8, 8)
    assert torch.allclose(single_channel(conv)(gray), conv(gray.expand(-1, 3, -1, -1)), atol=1e-6)


def test_tiny_models_keep_size_and_parameter_counts():
    x = torch.rand(1, 1, 64, 96)
    for net, params in ((UNeXt(), 1.47e6), (UNeXt(convs=(8, 16, 32), tokens=(64, 128)), 0.25e6), (EGEUNet(), 0.053e6)):
        assert net(x).shape == x.shape
        assert abs(sum(p.numel() for p in net.parameters()) / params - 1) < 0.02


def test_build_scratch_model_with_resolution_suffix():
    model = build_model("EGE-UNet@0.5", pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.rand(1, 1, 128, 192)).shape == (1, 1, 128, 192)


def test_on_ac_power(monkeypatch):
    import collections

    import psutil

    from src.resources import on_ac_power
    Battery = collections.namedtuple("Battery", "percent secsleft power_plugged")
    monkeypatch.setattr(psutil, "sensors_battery", lambda: Battery(50, 100, False))
    assert not on_ac_power()
    monkeypatch.setattr(psutil, "sensors_battery", lambda: Battery(50, 100, True))
    assert on_ac_power()
    monkeypatch.setattr(psutil, "sensors_battery", lambda: None)  # desktop without a battery
    assert on_ac_power()


def test_pareto_front():
    points = {"cheap_bad": (1, 50), "mid": (5, 60), "dominated": (6, 55), "costly_good": (10, 70), "tie": (5, 60)}
    assert pareto(points) == {"cheap_bad", "mid", "tie", "costly_good"}


def test_shortlist_adds_best_small_model():
    val = {"a": 0.70, "b": 0.69, "c": 0.68, "d": 0.60, "e": 0.65}
    params = {"a": 3e6, "b": 4e6, "c": 2e6, "d": 0.5e6, "e": 0.9e6}
    assert shortlist(val, params) == ["a", "b", "c", "e"]
    params["c"] = 0.8e6
    assert shortlist(val, params) == ["a", "b", "c"]


def test_seed_set_keeps_k_models_with_enough_small_ones():
    val = {f"big{i}": 0.80 - 0.01 * i for i in range(6)} | {"small0": 0.70, "small1": 0.69, "small2": 0.68, "small3": 0.67}
    params = {n: (0.5e6 if n.startswith("small") else 3e6) for n in val}
    picks = seed_set(val, params, k=5, min_small=2)
    assert picks == ["big0", "big1", "big2", "small0", "small1"]  # big3 and big4 make room for two small models
    assert seed_set(val, params, k=5, min_small=0) == ["big0", "big1", "big2", "big3", "big4"]


def test_family_labels():
    assert family("FPN-R50") == "Phase 1 reference"
    assert family("MobileViTXXS-FPN") == "Mobile hybrid + slim FPN"
    assert family("MobileNetV3S050-FPN") == "Mobile CNN + slim FPN"
    assert family("MobileNetV3L-FPN256") == "Decoder variant"
    assert family("EfficientNetB0-FPN-MicroNet") == "Pretraining variant"
    assert family("MobileNetV3L-FPN@0.5") == "Input resolution"
    assert family("EGE-UNet") == "Purpose-built tiny"
