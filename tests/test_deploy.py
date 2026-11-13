import torch

from src.deploy_int8 import ENCODER_KIND, Core, pipeline, policy, torch_runner
from src.models import build_model


def perturbed(name: str) -> torch.nn.Module:
    """A randomly initialized model whose FiLM layer is not zero, so the pixel-size path matters."""
    torch.manual_seed(0)
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    return model


def test_deployment_pipeline_matches_model_at_every_band():
    model = perturbed("TinyNetD-FPN+film+band40")
    core, decide = Core(model).eval(), policy(model)
    x = torch.rand(1, 1, 224, 320)
    seen = set()
    for nm in (3.0, 15.0, 80.0):  # bands 1/4, 1/2 and 1 at T = 40 nm/px
        factor, multiple = decide(nm)
        seen.add(factor)
        with torch.no_grad():
            expected = model(x, torch.tensor([[nm, 1.0]]))
            got = pipeline(torch_runner(core), x, nm, factor, multiple, core.uses_scale)
        assert torch.allclose(got, expected, atol=1e-4)
    assert seen == {0.25, 0.5, 1.0}


def test_deployment_pipeline_matches_uniform_scale_model():
    model = perturbed("TinyNetD-FPN@0.5")
    core, decide = Core(model).eval(), policy(model)
    x = torch.rand(1, 1, 256, 384)
    factor, multiple = decide(10.0)
    assert (factor, multiple) == (0.5, 64) and not core.uses_scale
    with torch.no_grad():
        assert torch.allclose(pipeline(torch_runner(core), x, 10.0, factor, multiple, False), model(x), atol=1e-4)


def test_encoder_conv_kinds():
    kind = lambda n: ENCODER_KIND.search(n).group(1)
    assert kind("/net/encoder/model/blocks.1/blocks.1.0/conv_pwl/Conv") == "conv_pwl"
    assert kind("/net/encoder/model/blocks.1/blocks.1.0/conv_pw/Conv") == "conv_pw"
    assert kind("/net/encoder/model/blocks.0/blocks.0.0/se/conv_reduce/Conv") == "conv_reduce"
    assert kind("/net/encoder/model/conv_stem/Conv") == "conv_stem"
    assert ENCODER_KIND.search("/net/decoder/seg_blocks.0/block/block.0/block/block.0/Conv") is None
