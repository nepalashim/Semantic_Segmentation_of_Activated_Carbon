"""Phase 3 E: CPU deployment with ONNX Runtime, fp32 and INT8 (RESEARCH_PLAN.md, Phase 3).

Models: D, the pre-registered combined model (all 15 checkpoints), and uniform 1/2 scale for reference
(its seed-0 checkpoints, the only ones saved in Phase 2). For each checkpoint the network inside the
resolution wrapper, input normalization included, is exported to ONNX (fp32). The resampling around
the network (area downscale to the image's band, reflect pad, crop, bilinear upsample) stays in
PyTorch, exactly as in src/models.py, and is part of every timing.

INT8 is ONNX Runtime static quantization of Conv layers: QDQ format, per-channel int8 weights, uint8
activations, MinMax calibration on 16 of that fold's training images at the size the network sees
them. Quantizing every layer costs about 24 Dice points on validation images, so which layers become
INT8 is decided by a sensitivity rule on validation images only (`sensitivity`): with the fold-0
seed-0 checkpoint, each group of convolutions (decoder and head; each encoder conv type: stem,
depthwise, expansion, projection, squeeze-excitation) is quantized alone, and a group is kept in
INT8 if it lowers mean validation Dice by at most 0.5 points. The rest stays fp32.

  sensitivity  per conv group on fold-0 validation images; also all layers, all convs and the recipe
  accuracy     every checkpoint on its test images: per-image Dice of PyTorch fp32, ORT fp32, ORT INT8
  latency      one checkpoint, the whole pipeline on one 1280x896 image with the network at full, 1/2
               and 1/4 scale; one thread pinned to the fastest core (src.resources) and all threads;
               median of 10 runs, then the median over 3 passes visited in different orders
  size         ONNX file size, fp32 and INT8

Writes results/deploy_int8.json; src/summarize_phase3.py turns it into tables.

Usage, plugged in and with the machine otherwise idle:
    python -m src.keep_awake .venv/Scripts/python.exe -m src.deploy_int8
"""

import argparse
import json
import random
import re
import statistics
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader

from src.data import PROJECT_ROOT, FullImageDataset, samples_by_name
from src.metrics import dice_iou
from src.models import Rescaled, ScaleBands, band_factor, build_model, call, takes_scale
from src.provenance import code_version
from src.resources import fastest_cpu, pinned, wait_for_ac_power
from src.splits import load_fold
from src.train import CHECKPOINT_DIR, RESULTS_DIR

# model: seeds with checkpoints. TinyNetD-FPN (native resolution) added in Phase 4, whose
# pre-registered rule chooses the deployment resolution on validation pore metrics.
MODELS = {"TinyNetD-FPN+film+band40": (0, 1, 2), "TinyNetD-FPN@0.5": (0,), "TinyNetD-FPN": (0,)}
SPLIT, FOLDS = "cv5", (0, 1, 2, 3, 4)
ONNX_DIR = CHECKPOINT_DIR / "onnx"
OUT = PROJECT_ROOT / "results" / "deploy_int8.json"
CALIBRATION_IMAGES = 16
FACTORS = (1.0, 0.5, 0.25)
THRESHOLD = 0.5
MAX_DROP = 0.5  # Dice points on validation images, per conv group
ENCODER_KIND = re.compile(r"/encoder/.*/(conv_stem|conv_dw|conv_pwl|conv_pw|conv_reduce|conv_expand|conv_head)/Conv$")


class Core(torch.nn.Module):
    """Input normalization + the network that the resolution wrapper runs."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        wrapper = model.net  # inside WithNormalization
        self.net = wrapper.net if isinstance(wrapper, (ScaleBands, Rescaled)) else wrapper
        self.mean, self.std = model.mean, model.std
        self.uses_scale = takes_scale(self.net)

    def forward(self, x, scale=None):
        return call(self.net, (x - self.mean) / self.std, scale)


def policy(model: torch.nn.Module):
    """nm/px -> (shrink factor, pad multiple), as the model's resolution wrapper decides it."""
    wrapper = model.net
    if isinstance(wrapper, ScaleBands):
        return lambda nm: (float(band_factor(torch.tensor([nm], dtype=torch.float32), wrapper.target_nm,
                                             wrapper.max_shrink)[0]), wrapper.multiple)
    if isinstance(wrapper, Rescaled):
        return lambda nm: (wrapper.scale, wrapper.multiple)
    return lambda nm: (1.0, 32)


def network_input(x: torch.Tensor, factor: float, multiple: int) -> tuple[torch.Tensor, int, int]:
    small = x if factor == 1.0 else F.interpolate(x, scale_factor=factor, mode="area")
    h, w = small.shape[-2:]
    pad_h, pad_w = -h % multiple, -w % multiple
    if pad_h or pad_w:
        small = F.pad(small, (0, pad_w, 0, pad_h), mode="reflect")
    return small, h, w


def feeds_for(small: torch.Tensor, nm: float, factor: float, uses_scale: bool) -> dict:
    feeds = {"x": small.numpy()}
    if uses_scale:
        feeds["scale"] = np.array([[nm, factor]], dtype=np.float32)
    return feeds


def pipeline(run, x: torch.Tensor, nm: float, factor: float, multiple: int, uses_scale: bool) -> torch.Tensor:
    """Logits at x's size; `run(small, feeds)` runs the network (PyTorch or an ORT session)."""
    small, h, w = network_input(x, factor, multiple)
    logits = run(small, feeds_for(small, nm, factor, uses_scale))[..., :h, :w]
    if logits.shape[-2:] != x.shape[-2:]:
        logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
    return logits


def ort_runner(session: ort.InferenceSession):
    return lambda small, feeds: torch.from_numpy(session.run(None, feeds)[0])


def torch_runner(core: Core):
    def run(small, feeds):
        scale = torch.from_numpy(feeds["scale"]) if "scale" in feeds else None
        return core(small, scale)
    return run


def session(path, threads: int | None) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads is not None:
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Feeds(CalibrationDataReader):
    def __init__(self, feeds: list[dict]):
        self.feeds = iter(feeds)

    def get_next(self):
        return next(self.feeds, None)


def export(core: Core, path):
    x = torch.zeros(1, 1, 448, 640)
    args = (x, torch.tensor([[10.0, 0.5]])) if core.uses_scale else (x,)
    names = ["x", "scale"] if core.uses_scale else ["x"]
    torch.onnx.export(core, args, str(path), input_names=names, output_names=["logits"], opset_version=17,
                      dynamic_axes={"x": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}}, dynamo=False)


def prepare(fp32_path):
    """ORT's pre-quantization graph optimization (conv-batchnorm folding etc.). Symbolic shape inference
    cannot resolve the dynamic image size through the FPN's resizes, so only ONNX's own runs."""
    prepared = fp32_path.with_suffix(".prep.onnx")
    quant_pre_process(str(fp32_path), str(prepared), skip_symbolic_shape=True)
    return prepared


def conv_groups(prepared) -> dict[str, list[str]]:
    """Conv node names by group: 'decoder+head' or the encoder conv type (timm EfficientNet naming)."""
    groups = {}
    for node in onnx.load(str(prepared)).graph.node:
        if node.op_type == "Conv":
            match = ENCODER_KIND.search(node.name)
            kind = match.group(1) if match else "encoder (other)" if "/encoder/" in node.name else "decoder+head"
            groups.setdefault(kind, []).append(node.name)
    return groups


def quantize(prepared, int8_path, calibration: list[dict], convs: list[str] | None, all_ops: bool = False):
    """INT8 for the Conv nodes in `convs` (all Conv nodes if None; every quantizable op if all_ops)."""
    every_conv = [n for names in conv_groups(prepared).values() for n in names]
    options = {} if all_ops else {"op_types_to_quantize": ["Conv"],
                                  "nodes_to_exclude": [n for n in every_conv if convs is not None and n not in convs]}
    quantize_static(str(prepared), str(int8_path), Feeds(calibration), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    calibrate_method=CalibrationMethod.MinMax, **options)


def load(name: str, fold: int, seed: int) -> torch.nn.Module:
    model = build_model(name, pretrained=False)
    state = torch.load(CHECKPOINT_DIR / name / f"{SPLIT}-f{fold}_seed{seed}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()


@torch.inference_mode()
def dice_scores(run, samples, decide, uses_scale) -> dict[str, float]:
    scores = {}
    for image, mask, name, scale in DataLoader(FullImageDataset(samples), batch_size=1):
        nm = float(scale[0, 0])
        factor, multiple = decide(nm)
        prob = pipeline(run, image, nm, factor, multiple, uses_scale).float().sigmoid()
        p, g = (prob[0, 0] > THRESHOLD).numpy(), mask[0, 0].numpy()
        scores[name[0]] = dice_iou(int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum()))[0]
    return scores


@torch.inference_mode()
def calibration_feeds(samples, decide, uses_scale, n=CALIBRATION_IMAGES, seed=0) -> list[dict]:
    picks = random.Random(seed).sample(samples, min(n, len(samples)))
    feeds = []
    for image, _, _, scale in DataLoader(FullImageDataset(picks), batch_size=1):
        nm = float(scale[0, 0])
        factor, multiple = decide(nm)
        small, _, _ = network_input(image, factor, multiple)
        feeds.append(feeds_for(small, nm, factor, uses_scale))
    return feeds


def sensitivity(name: str) -> dict:
    """The INT8 recipe from fold-0 validation images: conv groups whose INT8 costs <= MAX_DROP Dice."""
    model = load(name, FOLDS[0], MODELS[name][0])
    core, decide = Core(model).eval(), policy(model)
    parts = load_fold(SPLIT, FOLDS[0])
    calibration = calibration_feeds(samples_by_name(parts["train"]), decide, core.uses_scale)
    val = samples_by_name(parts["val"])
    fp32_path, trial = ONNX_DIR / f"{name}_sensitivity.onnx", ONNX_DIR / f"{name}_sensitivity.int8.onnx"
    export(core, fp32_path)
    prepared = prepare(fp32_path)
    groups = conv_groups(prepared)
    reference = dice_scores(ort_runner(session(fp32_path, None)), val, decide, core.uses_scale)

    def drop(convs, all_ops=False) -> dict:
        quantize(prepared, trial, calibration, convs, all_ops)
        scores = dice_scores(ort_runner(session(trial, None)), val, decide, core.uses_scale)
        diff = np.array([100 * (scores[n] - reference[n]) for n in reference])
        return {"mean": float(diff.mean()), "worst": float(diff.min())}

    result = {"fp32_val_dice": 100 * float(np.mean(list(reference.values()))), "groups": {},
              "all_ops": drop(None, all_ops=True), "all_convs": drop(None)}
    for kind, convs in groups.items():
        result["groups"][kind] = {"convs": len(convs), **drop(convs)}
        print(f"  {kind:16s} {len(convs):3d} convs  {result['groups'][kind]['mean']:+.2f}", flush=True)
    result["int8_groups"] = [k for k, v in result["groups"].items() if v["mean"] >= -MAX_DROP]
    result["recipe"] = drop([n for k in result["int8_groups"] for n in groups[k]])
    for path in (fp32_path, trial, prepared):
        path.unlink()
    return result


def median_ms(fn, warmup=3, repeats=10) -> float:
    times = []
    for i in range(warmup + repeats):
        start = time.perf_counter()
        fn()
        if i >= warmup:
            times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


@torch.inference_mode()
def timings(core: Core, fp32_path, int8_path, image: torch.Tensor, factors, multiple: int, passes: int = 3,
            cpu: int | None = None) -> dict:
    """{runtime: {threads: {factor: ms}}}: the whole pipeline on one image, median over passes. One-thread runs
    are pinned to `cpu` (default: the fastest logical CPU by src.resources.fastest_cpu)."""
    nm, cpu = 10.0, fastest_cpu() if cpu is None else cpu
    cases = [(rt, th, f) for rt in ("torch_fp32", "ort_fp32", "ort_int8") for th in ("1", "all") for f in factors]
    results = {c: [] for c in cases}
    all_threads = torch.get_num_threads()
    for p in range(passes):
        order = cases if p == 0 else cases[::-1] if p == 1 else random.Random(p).sample(cases, len(cases))
        for rt, th, f in order:
            wait_for_ac_power()
            torch.set_num_threads(1 if th == "1" else all_threads)
            if rt == "torch_fp32":
                run = torch_runner(core)
            else:
                run = ort_runner(session(fp32_path if rt == "ort_fp32" else int8_path, 1 if th == "1" else None))
            with pinned([cpu] if th == "1" else None):
                results[(rt, th, f)].append(median_ms(lambda: pipeline(run, image, nm, f, multiple, core.uses_scale)))
    torch.set_num_threads(all_threads)
    out = {}
    for (rt, th, f), values in results.items():
        out.setdefault(rt, {}).setdefault(th, {})[str(f)] = {"median": statistics.median(values), "passes": values}
    return {"pinned_cpu": cpu, "all_threads": all_threads, "ms": out}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--timing-only", action="store_true",
                        help="only re-time models already in the results file (their ONNX files must exist)")
    parser.add_argument("--cpu", type=int, help="logical CPU for one-thread timing (default: the fastest)")
    args = parser.parse_args()
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    ONNX_DIR.mkdir(parents=True, exist_ok=True)

    for name in args.models:
        if args.timing_only:
            entry = results[name]
        else:
            print(f"{name}: INT8 sensitivity on fold-{FOLDS[0]} validation images", flush=True)
            entry = {"model": name, "code": code_version(), "onnxruntime": ort.__version__,
                     "sensitivity": sensitivity(name), "checkpoints": {}}
            int8_groups = entry["sensitivity"]["int8_groups"]
            print(f"  INT8 groups: {', '.join(int8_groups)}; recipe on validation "
                  f"{entry['sensitivity']['recipe']['mean']:+.2f}", flush=True)
        for seed in () if args.timing_only else MODELS[name]:
            for fold in FOLDS:
                tag = f"{SPLIT}-f{fold}_seed{seed}"
                model = load(name, fold, seed)
                core, decide = Core(model).eval(), policy(model)
                fp32_path, int8_path = ONNX_DIR / f"{name}_{tag}.onnx", ONNX_DIR / f"{name}_{tag}.int8.onnx"
                parts = load_fold(SPLIT, fold)
                export(core, fp32_path)
                prepared = prepare(fp32_path)
                groups = conv_groups(prepared)
                quantize(prepared, int8_path, calibration_feeds(samples_by_name(parts["train"]), decide, core.uses_scale),
                         [n for k in int8_groups for n in groups[k]])
                prepared.unlink()
                test = samples_by_name(parts["test"])
                ours = json.loads((RESULTS_DIR / name / f"{tag}.json").read_text())
                entry["checkpoints"][tag] = {
                    "torch_fp32_run": {r["name"]: r["dice"] for r in ours["per_image"]},
                    "torch_fp32": dice_scores(torch_runner(core), test, decide, core.uses_scale),
                    "ort_fp32": dice_scores(ort_runner(session(fp32_path, None)), test, decide, core.uses_scale),
                    "ort_int8": dice_scores(ort_runner(session(int8_path, None)), test, decide, core.uses_scale)}
                entry["size_bytes"] = {"fp32": fp32_path.stat().st_size, "int8": int8_path.stat().st_size}
                c = entry["checkpoints"][tag]
                print(f"  {tag}: test Dice torch {100 * np.mean(list(c['torch_fp32'].values())):.2f}  "
                      f"ORT fp32 {100 * np.mean(list(c['ort_fp32'].values())):.2f}  "
                      f"INT8 {100 * np.mean(list(c['ort_int8'].values())):.2f}", flush=True)
        if not args.skip_timing:
            first = f"{SPLIT}-f{FOLDS[0]}_seed{MODELS[name][0]}"
            model = load(name, FOLDS[0], MODELS[name][0])
            core, wrapper = Core(model).eval(), model.net
            factors = FACTORS if isinstance(wrapper, ScaleBands) else (wrapper.scale,) if isinstance(wrapper, Rescaled) else (1.0,)
            image = FullImageDataset(samples_by_name(load_fold(SPLIT, FOLDS[0])["test"][:1]))[0][0][None]
            entry["timing"] = timings(core, ONNX_DIR / f"{name}_{first}.onnx", ONNX_DIR / f"{name}_{first}.int8.onnx",
                                      image, factors, getattr(wrapper, "multiple", 32), cpu=args.cpu)
            entry["timing"]["code"] = code_version()
            for rt, by_threads in entry["timing"]["ms"].items():
                print(f"  {rt}: " + "  ".join(f"{th} thr " + ", ".join(f"x{f}: {v['median']:.1f} ms" for f, v in fs.items())
                                             for th, fs in by_threads.items()), flush=True)
        results[name] = entry
        OUT.write_text(json.dumps(results, indent=1))
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
