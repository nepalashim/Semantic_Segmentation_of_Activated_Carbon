"""Phase 3 tables (results/phase3_summary.md): pixel-size bands, FiLM, distillation and the combined model.

Design and rules: RESEARCH_PLAN.md, Phase 3. Selection used validation Dice only (src/select_phase3.py,
results/phase3_choices.json); this script reports, it decides nothing.

  Variants    every Phase 3 model next to its baseline: expected one-thread CPU time, test and
              validation Dice, the paired per-image test difference to the baseline (95% interval
              bootstrapped over zoom series, Holm-corrected Wilcoxon p over series means), filtered
              pore F1, porosity error, median training time
  Dice vs CPU TinyNetD-FPN at every resolution policy: native, uniform 1/2 and 1/4, and the bands
  Equal cost  band40 vs uniform 1/2 (same expected CPU time), paired on test images
  RQ3         per image, (gain of a change on TinyNetD-FPN) - (its gain on FPN-R50), for FiLM and for
              the band T*; supported if the series-bootstrap interval lies above 0
  Magnification  the same gains by magnification band

The CPU time of a banded model is the mean over images of the one-thread time at each image's shrink
factor (results/resources.csv rows at full, 1/2 and 1/4 scale). Under cv5 every image is a test
image once, so this is also the mean over test images. FiLM adds an MLP on one number and a
per-channel scale and shift, so it is costed as its base model; E (INT8 + ONNX Runtime) measures D.

Usage:  python -m src.summarize_phase3
"""

import csv
import json

import numpy as np
import torch
from scipy.stats import wilcoxon

from src.data import PROJECT_ROOT, list_samples, pixel_sizes
from src.models import band_factor, band_target, parse_mods, parse_name
from src.summarize import MAGNIFICATION_BANDS, holm, load, magnifications, paired_test, per_image_dice, pm, series_interval

RESULTS = PROJECT_ROOT / "results"
OUT = RESULTS / "phase3_summary.md"
CHOICES = RESULTS / "phase3_choices.json"
DEPLOY = RESULTS / "deploy_int8.json"
STUDENT, HEAVY, TEACHER = "TinyNetD-FPN", "FPN-R50", "MobileNetV3L-FPN256"
OURS_ROWS = lambda r: r["per_image"]


def base_of(name: str) -> str:
    """The baseline a variant is compared with: its plain model (TinyNetD-FPN for TinyNetD-FPN+film+band40)."""
    return parse_name(name)[0]


def expected_ms(name: str, ms: dict[str, float], nm: list[float]) -> float:
    """Mean one-thread CPU time over all images for a model name with '@' or '+band' (FiLM costed as its base)."""
    core = parse_mods(name)[0]
    target = band_target(name)
    if target is None:
        return ms.get(core, float("nan"))
    base = base_of(name)
    at = {1.0: ms[base], 0.5: ms[f"{base}@0.5"], 0.25: ms[f"{base}@0.25"]}
    return float(np.mean([at[f] for f in band_factor(torch.tensor(nm), target).tolist()]))


def band_shares(target: float, nm: list[float]) -> str:
    factors = band_factor(torch.tensor(nm), target).tolist()
    return " / ".join(f"{100 * factors.count(f) / len(factors):.0f}%" for f in (1.0, 0.5, 0.25))


def gain_difference(a: dict, a0: dict, b: dict, b0: dict, groups: dict) -> dict:
    """Per image, (a - a0) - (b - b0) in Dice points, on images all four were tested on."""
    names = sorted(set(a) & set(a0) & set(b) & set(b0))
    diff = np.array([100 * ((a[n] - a0[n]) - (b[n] - b0[n])) for n in names])
    ids = np.array([groups[n] for n in names])
    per_series = np.array([diff[ids == g].mean() for g in np.unique(ids)])
    return {"n": len(names), "n_groups": len(per_series), "tiny_gain": 100 * float(np.mean([a[n] - a0[n] for n in names])),
            "heavy_gain": 100 * float(np.mean([b[n] - b0[n] for n in names])), "diff": float(diff.mean()),
            "interval": series_interval(diff, ids), "p_groups": float(wilcoxon(per_series).pvalue)}


def fmt_delta(t: dict | None, p: float | None = None) -> str:
    if not t:
        return "–"
    cell = f"{t['diff']:+.1f} ({t['interval'][0]:+.1f} to {t['interval'][1]:+.1f})"
    return cell + (f" | {p:.2g}" if p is not None else "")


def main():
    with open(RESULTS / "resources.csv", newline="") as f:
        cost = {r["model"]: r for r in csv.DictReader(f) if r["input"] == "native"}
    ms = {m: float(r["cpu_ms_1threads"]) for m, r in cost.items()}
    filtered = {}
    if (RESULTS / "pore_filter.csv").exists():
        with open(RESULTS / "pore_filter.csv", newline="") as f:
            filtered = {r["method"]: r for r in csv.DictReader(f) if r["min_area"] == "cross-fitted"}
    groups = json.loads((PROJECT_ROOT / "splits" / "groups.json").read_text())
    choices = json.loads(CHOICES.read_text()) if CHOICES.exists() else {}
    nm = [pixel_sizes()[s["name"]] for s in list_samples()]
    runs = load("ours/*/cv5-f*_seed*.json")

    variants = sorted(m for m in runs if "+" in m)
    tiny = [STUDENT, f"{STUDENT}@0.5", f"{STUDENT}@0.25"] + [m for m in variants if base_of(m) == STUDENT]
    heavy = [HEAVY] + [m for m in variants if base_of(m) == HEAVY]
    models = [m for m in tiny + heavy + [TEACHER] if runs.get(m)]

    scores = {m: per_image_dice(runs[m], OURS_ROWS) for m in models}
    val = {m: 100 * float(np.mean([r["best_val_dice"] for r in runs[m]])) for m in models}
    test = {m: 100 * float(np.mean([r["test"]["dice_mean"] for r in runs[m]])) for m in models}
    cpu = {m: expected_ms(m, ms, nm) for m in models}
    tests = {m: paired_test(scores[m], scores[base_of(m)], groups) for m in models
             if m != base_of(m) and base_of(m) in scores and m != TEACHER}
    tests = {m: t for m, t in tests.items() if t}
    adjusted = dict(zip(tests, holm([t["p_groups"] for t in tests.values()])))
    params = lambda m: (float(cost[m]["params"]) if m in cost else runs[m][0]["params"]) / 1e6
    on_ac = lambda m: [r for r in runs[m] if all(r.get("ac_power", {"start": True}).values())]  # cost only from runs on AC
    median_min = lambda m: float(np.median([r["train_seconds"] for r in on_ac(m)])) / 60
    unplugged = {m: len(runs[m]) - len(on_ac(m)) for m in models if len(on_ac(m)) < len(runs[m])}

    lines = ["# Phase 3 summary", "",
             "Leak-free cv5, our recipe, 3 seeds (15 runs per model); ± = std across runs. Design and selection rules: "
             "RESEARCH_PLAN.md, Phase 3; selection used validation Dice only (results/phase3_choices.json), test Dice "
             "decides nothing. CPU ms = expected one-thread time per 1280×896 image on the laptop CPU, averaged over all "
             "127 images at each image's band (FiLM costed as its base model). Δ test = paired difference to the plain "
             "model on per-image test Dice, 95% interval bootstrapped over zoom series; p = Wilcoxon over series means, "
             "Holm-corrected across the rows. Δ val = difference in mean validation Dice (the selection quantity). "
             "Train min = median over runs; training time and energy use only runs on AC power from start to end"
             + (" (excluded: " + ", ".join(f"{m} {n}" for m, n in unplugged.items()) + ")" if unplugged else "")
             + ".", "",
             "| Model | Params (M) | CPU ms | Test Dice | Val Dice | Δ val | Δ test (95% CI) | p | Pore F1 filtered "
             "| Porosity err (pp) | Train min | Train Wh |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        rs, t = runs[m], tests.get(m)
        dval = f"{val[m] - val[base_of(m)]:+.2f}" if m != base_of(m) and m != TEACHER else "–"
        f1 = f"{float(filtered[m]['pore_f1']):.1f}" if m in filtered else "–"
        label = f"{m} (teacher)" if m == TEACHER else m
        lines.append(f"| {label} | {params(m):.3f} | {cpu[m]:.0f} | {pm(r['test']['dice_mean'] for r in rs)} "
                     f"| {pm(r['best_val_dice'] for r in rs)} | {dval} | {fmt_delta(t, adjusted.get(m))}"
                     + ("" if t else " | –") + f" | {f1} | {pm((r['test']['porosity_abs_err_pp'] for r in rs), scale=1, digits=2)} "
                     f"| {median_min(m):.1f} | {pm((r['train_wh'] for r in on_ac(m)), scale=1, digits=2)} |")

    if choices:
        c, h = choices.get("combined", {}), choices.get("heavy_band", {})
        lines += ["", "## Pre-registered choices (validation Dice)", ""]
        if c:
            base = c["baseline_validation_dice"]
            lines += [f"- Keep FiLM / distillation if validation Dice ≥ {base:.2f} + 0.5 = {base + 0.5:.2f}: "
                      + ", ".join(f"{m} {v:.2f} → {'kept' if m in c['kept'] else 'dropped'}"
                                  for m, v in c["modifier_validation_dice"].items()) + "."]
        if h:
            lines += ["- T* (best band on TinyNetD-FPN): " + ", ".join(f"T = {t}: {v:.2f}" for t, v in h["validation_dice"].items())
                      + f" → **T* = {h['target']}**, so FPN-R50 ran with +band{h['target']}."]
        if c:
            best = max(c["policy_validation_dice"].values())
            lines += [f"- Resolution policy: cheapest within 0.5 of the best ({best:.2f}, so ≥ {best - 0.5:.2f}): "
                      + ", ".join(f"{p or 'native'} {v:.2f} at {c['policy_expected_ms'][p]:.0f} ms"
                                  for p, v in c["policy_validation_dice"].items())
                      + f" → **{c['policy']}**. Combined model D = **{c['model']}**."]

    policies = [m for m in [STUDENT, f"{STUDENT}+band10", f"{STUDENT}+band20", f"{STUDENT}@0.5", f"{STUDENT}+band40",
                            f"{STUDENT}@0.25"] if m in runs]
    lines += ["", f"## Dice vs CPU: {STUDENT} at each resolution policy", "",
              "Share of images at full / ½ / ¼ scale for each band; uniform policies put every image at one scale.", "",
              "| Policy | Images at 1 / ½ / ¼ | CPU ms | Val Dice | Test Dice |", "|---|---|---|---|---|"]
    for m in policies:
        target, scale = band_target(m), parse_name(m)[1]
        share = band_shares(target, nm) if target else " / ".join("100%" if s == scale else "0%" for s in (1.0, 0.5, 0.25))
        policy = m.removeprefix(STUDENT) or "native"
        lines.append(f"| {policy} | {share} | {cpu[m]:.0f} | {val[m]:.1f} | {test[m]:.1f} |")

    pairs = [(f"{STUDENT}+band40", f"{STUDENT}@0.5"), (f"{STUDENT}+band20", f"{STUDENT}@0.5"),
             (f"{STUDENT}+band20", STUDENT), (f"{STUDENT}+band40", STUDENT)]
    pairs = [(a, b) for a, b in pairs if a in scores and b in scores]
    if pairs:
        cmp = {pair: paired_test(scores[pair[0]], scores[pair[1]], groups) for pair in pairs}
        adj = dict(zip(cmp, holm([t["p_groups"] for t in cmp.values()])))
        lines += ["", "## Bands vs uniform scaling and native, paired on test images", "",
                  "| Comparison | CPU ms | Δ test (95% CI) | p |", "|---|---|---|---|"]
        for (a, b), t in cmp.items():
            lines.append(f"| {a.removeprefix(STUDENT)} − {b.removeprefix(STUDENT) or 'native'} "
                         f"| {cpu[a]:.0f} vs {cpu[b]:.0f} | {fmt_delta(t, adj[(a, b)])} |")

    changes = [mod for mod in ("+film", f"+band{choices.get('heavy_band', {}).get('target', '')}")
               if f"{STUDENT}{mod}" in scores and f"{HEAVY}{mod}" in scores]
    if changes:
        rq3 = {mod: gain_difference(scores[f"{STUDENT}{mod}"], scores[STUDENT], scores[f"{HEAVY}{mod}"], scores[HEAVY], groups)
               for mod in changes}
        adj = dict(zip(rq3, holm([t["p_groups"] for t in rq3.values()])))
        lines += ["", "## RQ3: does pixel-size information help the tiny model more than the heavy one?", "",
                  f"Per test image: (Dice gain of the change on {STUDENT}) − (its gain on {HEAVY}), Dice points. "
                  "Supported if the 95% interval, bootstrapped over zoom series, lies above 0. p = Wilcoxon over "
                  "series means of the difference, Holm-corrected over the two changes.", "",
                  f"| Change | Images (series) | Gain on {STUDENT} | Gain on {HEAVY} | Difference (95% CI) | p | Supported |",
                  "|---|---|---|---|---|---|---|"]
        for mod, t in rq3.items():
            ok = "yes" if t["interval"][0] > 0 else "no"
            lines.append(f"| {mod} | {t['n']} ({t['n_groups']}) | {t['tiny_gain']:+.1f} | {t['heavy_gain']:+.1f} "
                         f"| {t['diff']:+.1f} ({t['interval'][0]:+.1f} to {t['interval'][1]:+.1f}) | {adj[mod]:.2g} | {ok} |")

        mags = magnifications()
        lines += ["", "## Gains by magnification (test Dice points, mean over images)", "",
                  f"Phase 1 found FPN-R50's lead over small models largest at low magnification. Columns: gain on "
                  f"{STUDENT} / gain on {HEAVY}.", "",
                  "| Magnification | Images | " + " | ".join(changes) + f" | {HEAVY} − {STUDENT} |",
                  "|---|---|" + "---|" * (len(changes) + 1)]
        for low, high in MAGNIFICATION_BANDS:
            names = [n for n in scores[STUDENT] if low <= mags[n] < high and n in scores[HEAVY]]
            if not names:
                continue
            gain = lambda m, b: 100 * float(np.mean([scores[m][n] - scores[b][n] for n in names]))
            label = (f"below ×{high:,.0f}" if low == 0 else f"×{low:,.0f} and above" if high == float("inf")
                     else f"×{low:,.0f}–{high:,.0f}")
            cells = [f"{gain(STUDENT + mod, STUDENT):+.1f} / {gain(HEAVY + mod, HEAVY):+.1f}" for mod in changes]
            lines.append(f"| {label} | {len(names)} | " + " | ".join(cells) + f" | {gain(HEAVY, STUDENT):+.1f} |")

    if DEPLOY.exists():
        lines += deploy_section(json.loads(DEPLOY.read_text()), groups, nm)

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(PROJECT_ROOT)}")


def deploy_section(data: dict, groups: dict, nm: list[float]) -> list[str]:
    """E (src/deploy_int8.py): INT8 sensitivity, test accuracy per runtime, CPU time and file size."""
    lines = ["", "## E: CPU deployment with ONNX Runtime, fp32 and INT8", "",
             "The network is exported to ONNX; resampling around it stays in PyTorch and is timed with it. INT8 = "
             "static quantization of Conv layers (QDQ, per-channel int8 weights, uint8 activations, MinMax calibration "
             "on 16 training images of the fold). Which conv groups become INT8 is decided on fold-0 validation images: "
             "a group is kept if quantizing it alone costs ≤ 0.5 Dice points.", "",
             "### INT8 sensitivity (fold-0 validation images, Dice points vs ONNX fp32)", "",
             "| Model | Quantized | Convs | Mean Δ | Worst image | INT8 |", "|---|---|---|---|---|---|"]
    for name, e in data.items():
        s = e["sensitivity"]
        for kind, v in s["groups"].items():
            lines.append(f"| {name} | {kind} | {v['convs']} | {v['mean']:+.2f} | {v['worst']:+.1f} "
                         f"| {'yes' if kind in s['int8_groups'] else 'no'} |")
        for label, key in (("every layer", "all_ops"), ("every conv", "all_convs"), ("**recipe**", "recipe")):
            lines.append(f"| {name} | {label} | | {s[key]['mean']:+.2f} | {s[key]['worst']:+.1f} | |")

    lines += ["", "### Test accuracy by runtime (all checkpoints; Δ paired per image, averaged over seeds)", "",
              "| Model | Checkpoints | PyTorch fp32 | ONNX fp32 | ONNX INT8 | Δ INT8 − fp32 (95% CI) | Max per-image "
              "\\|ONNX − PyTorch\\| fp32 |", "|---|---|---|---|---|---|---|"]
    for name, e in data.items():
        ckpts = e["checkpoints"].values()
        mean = lambda rt: 100 * float(np.mean([np.mean(list(c[rt].values())) for c in ckpts]))
        per_image = lambda rt: {n: float(np.mean([c[rt][n] for c in ckpts if n in c[rt]]))
                                for n in {n for c in ckpts for n in c[rt]}}
        t = paired_test(per_image("ort_int8"), per_image("ort_fp32"), groups)
        gap = max(abs(c["ort_fp32"][n] - c["torch_fp32_run"][n]) for c in ckpts for n in c["ort_fp32"])
        lines.append(f"| {name} | {len(e['checkpoints'])} | {mean('torch_fp32_run'):.2f} | {mean('ort_fp32'):.2f} "
                     f"| {mean('ort_int8'):.2f} | {fmt_delta(t)} | {100 * gap:.3f} |")

    lines += ["", "### CPU time per 1280×896 image and model file size", "",
              "Expected time = mean over the 127 images at each image's network input scale; per-scale columns are "
              "one-thread times, pinned to one performance core (logical CPU in results/deploy_int8.json; PyTorch "
              "times agree with results/resources.csv). 'all' = all threads: on this hybrid CPU, ONNX Runtime's "
              "default thread pool is slower than one thread, so one thread is the deployment setting.", "",
              "| Model | Runtime | Expected ms, 1 thread | Expected ms, all | ×1 | ×½ | ×¼ | File MB |",
              "|---|---|---|---|---|---|---|---|"]
    for name, e in data.items():
        if "timing" not in e:
            continue
        target = band_target(name)
        factors = band_factor(torch.tensor(nm), target).tolist() if target else [parse_name(name)[1]] * len(nm)
        ms = e["timing"]["ms"]
        for rt, label in (("torch_fp32", "PyTorch fp32"), ("ort_fp32", "ONNX fp32"), ("ort_int8", "ONNX INT8")):
            expected = lambda th: float(np.mean([ms[rt][th][str(f)]["median"] for f in factors]))
            cells = [f"{ms[rt]['1'][str(f)]['median']:.0f}" if str(f) in ms[rt]["1"] else "–" for f in (1.0, 0.5, 0.25)]
            size = {"ort_fp32": e["size_bytes"]["fp32"], "ort_int8": e["size_bytes"]["int8"]}.get(rt)
            size_cell = f"{size / 2**20:.2f}" if size else "–"
            lines.append(f"| {name} | {label} | {expected('1'):.0f} | {expected('all'):.0f} | " + " | ".join(cells)
                         + f" | {size_cell} |")
    return lines


if __name__ == "__main__":
    main()
