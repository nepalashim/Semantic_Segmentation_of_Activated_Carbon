"""Paper figures that the phase summaries do not already make (Phase 6).

  results/figures/paper_pareto.png    test Dice against parameters and one-thread CPU time (Phases 1-3):
                                      every model at full resolution, the lower-resolution variants, the
                                      classical methods, and the deployed INT8 build of the tiny model
  results/figures/paper_protocol.png  the paper's protocol against ours for its four models (Phase 1):
                                      leaked vs clean test images of its split, and its recipe vs ours on cv5

The other paper figures are results/figures/phase4_psd.png, phase4_porosity_bland_altman.png,
phase5_learning_curves.png and phase6_failures.png. Numbers come from the saved results only.

Usage:  python -m src.paper_figures
"""

import csv
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.data import PROJECT_ROOT  # noqa: E402
from src.models import PHASE1_MODELS, PHASE2_MODELS  # noqa: E402
from src.splits import leaked_test_images, load_fold  # noqa: E402
from src.summarize import OURS, PAPER, leak_means, load  # noqa: E402
from src.summarize_phase2 import pareto  # noqa: E402
from src.summarize_phase4 import BLUE, INK, MUTED, ORANGE  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"
TINY, HEAVY = "TinyNetD-FPN", "FPN-R50"
GREY, LIGHT = "#8a8985", "#c9c8c3"
NAMES = {"MONAI-UNet": "MONAI U-Net\n(the paper's U-Net)", "otsu": "Otsu", "rf": "random forest",
         "adaptive": "adaptive threshold", "watershed": "watershed"}


def style(ax, xlabel: str, ylabel: str | None):
    ax.set_xlabel(xlabel, fontsize=8, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)
    ax.tick_params(labelsize=7, colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(color="#e6e5e0", lw=0.6)
    ax.set_axisbelow(True)


def accuracy_and_cost() -> dict:
    with open(RESULTS / "resources.csv", newline="") as f:
        cost = {r["model"]: r for r in csv.DictReader(f) if r["input"] == "native"}
    runs = load("ours/*/cv5-f*_seed*.json")
    classical = load("classical/*/cv5-f*.json")
    dice = lambda rs: 100 * float(np.mean([r["test"]["dice_mean"] for r in rs]))
    native = [m for m in PHASE1_MODELS + PHASE2_MODELS if runs.get(m) and m in cost]
    scaled = sorted(m for m in runs if "@" in m and m in cost)
    out = {"native": {m: (float(cost[m]["params"]), float(cost[m]["cpu_ms_1threads"]), dice(runs[m])) for m in native},
           "scaled": {m: (float(cost[m]["cpu_ms_1threads"]), dice(runs[m])) for m in scaled},
           "classical": {m: (float(np.mean([r.get("cpu_ms_per_image", 1000 * r.get("cpu_s_per_image", np.nan)) for r in rs])),
                             dice(rs)) for m, rs in classical.items()}}
    int8 = json.loads((RESULTS / "deploy_int8.json").read_text())[TINY]
    per_image = lambda key: np.mean([v["dice"] if isinstance(v, dict) else v
                                     for c in int8["checkpoints"].values() for v in c[key].values()])
    out["int8"] = {"ms": int8["timing"]["ms"]["ort_int8"]["1"]["1.0"]["median"],
                   "dice_change": 100 * (per_image("ort_int8") - per_image("torch_fp32"))}
    return out


def pareto_figure(data: dict, path):
    native, scaled, classical = data["native"], data["scaled"], data["classical"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    # left: parameters (classical methods have none)
    front = pareto({m: (p, d) for m, (p, _, d) in native.items()})
    for m, (p, _, d) in native.items():
        colour = ORANGE if m == TINY else BLUE if m == HEAVY else GREY
        left.scatter(p / 1e6, d, s=34 if colour != GREY else 18, color=colour, zorder=3, edgecolor="white", linewidth=0.5)
    pts = sorted((native[m][0] / 1e6, native[m][2]) for m in front)
    left.step([x for x, _ in pts], [y for _, y in pts], where="post", color=INK, lw=0.8, ls="--", zorder=2)
    left.axvline(1.0, color=MUTED, lw=0.6, ls=":")
    left.text(1.05, 46, "1 M parameters", fontsize=7, color=MUTED, rotation=90, va="bottom")
    left.set_xscale("log")
    style(left, "Parameters (millions, log scale)", "Test Dice (%), leak-free 5-fold CV")
    left.set_title("Accuracy against model size", fontsize=9, color=INK)

    # right: one-thread CPU time at 1280x896
    points = {m: (ms, d) for m, (_, ms, d) in native.items()} | scaled | classical
    front = pareto(points)
    right.scatter([v[0] for v in scaled.values()], [v[1] for v in scaled.values()], s=18, facecolor="white",
                  edgecolor=GREY, linewidth=0.9, zorder=3, label="Learned, lower input resolution")
    right.scatter([v[0] for v in classical.values()], [v[1] for v in classical.values()], s=26, marker="s", color=LIGHT,
                  edgecolor=GREY, linewidth=0.6, zorder=3, label="Classical")
    for m, (_, ms, d) in native.items():
        colour = ORANGE if m == TINY else BLUE if m == HEAVY else GREY
        right.scatter(ms, d, s=34 if colour != GREY else 18, color=colour, zorder=4, edgecolor="white", linewidth=0.5,
                      label="Learned, full resolution" if m == PHASE2_MODELS[0] else None)
    pts = sorted(points[m] for m in front)
    right.step([x for x, _ in pts], [y for _, y in pts], where="post", color=INK, lw=0.8, ls="--", zorder=2, label="Pareto front")
    tiny_ms, tiny_dice = native[TINY][1], native[TINY][2]
    int8_ms, int8_dice = data["int8"]["ms"], tiny_dice + data["int8"]["dice_change"]
    right.annotate("", xy=(int8_ms, int8_dice), xytext=(tiny_ms, tiny_dice),
                   arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 1.2}, zorder=5)
    right.scatter(int8_ms, int8_dice, s=34, facecolor="white", edgecolor=ORANGE, linewidth=1.4, zorder=6)
    right.set_xscale("log")
    style(right, "One-thread CPU time per 1280×896 image (ms, log scale)", None)
    right.set_title("Accuracy against CPU time", fontsize=9, color=INK)

    # direct labels (text in ink; the coloured mark carries identity)
    def label(ax, x, y, text, dx=6, dy=0, ha="left"):
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK, ha=ha, va="center")
    for ax, x_of in ((left, lambda m: native[m][0] / 1e6), (right, lambda m: native[m][1])):
        label(ax, x_of(HEAVY), native[HEAVY][2], "FPN-R50", dx=-6, dy=7, ha="right")
    label(left, native["MONAI-UNet"][0] / 1e6, native["MONAI-UNet"][2], NAMES["MONAI-UNet"], dx=6, dy=-10)
    label(right, native["MONAI-UNet"][1], native["MONAI-UNet"][2], NAMES["MONAI-UNet"], dx=0, dy=-14, ha="center")
    label(left, native[TINY][0] / 1e6, native[TINY][2], "TinyNetD-FPN", dx=-6, dy=7, ha="right")
    label(right, tiny_ms, tiny_dice, "TinyNetD-FPN", dx=8, dy=-9)
    right.annotate("TinyNetD-FPN, INT8\n(ONNX Runtime)", (int8_ms, int8_dice), xytext=(-120, 18), textcoords="offset points",
                   fontsize=7, color=INK, ha="left", va="center",
                   arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6, "shrinkB": 4})
    for m, (ms, d) in classical.items():
        label(right, ms, d, NAMES.get(m, m), dx=0 if m == "otsu" else 6, dy=9 if m == "otsu" else -8 if m == "watershed" else 0,
              ha="center" if m == "otsu" else "left")
    handles, names = right.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=len(names), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def protocol_figure(path):
    """Dumbbells: orange = the condition in the paper, blue = the corrected one."""
    paper_split = load("paper_protocol/*/paper_seed42_seed*.json", PHASE1_MODELS)
    paper_cv = load("paper_protocol/*/cv5-f*_seed*.json", PHASE1_MODELS)
    ours = load("ours/*/cv5-f*_seed*.json", PHASE1_MODELS)
    leaked = leaked_test_images(load_fold("paper_seed42"))
    models = [m for m in ("FPN-R50", "DeepLabV3Plus-R50", "UNet-R50", "MONAI-UNet") if m in paper_split]
    rows = []
    for m in models:
        leak, clean = leak_means(paper_split[m], PAPER[1], leaked)
        rows.append((m, 100 * np.mean(leak), 100 * np.mean(clean),
                     100 * np.mean([PAPER[0](r)["dice_mean"] for r in paper_cv[m]]),
                     100 * np.mean([OURS[0](r)["dice_mean"] for r in ours[m]])))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 2.9), sharey=True)
    n_test = len(load_fold("paper_seed42")["test"])
    panels = ((axes[0], 1, 2, f"{len(leaked)} test images overlapping training images", f"the other {n_test - len(leaked)}",
               "Leakage on the paper's split (paper's recipe)"),
              (axes[1], 3, 4, "paper's recipe", "our recipe", "Recipe on leak-free 5-fold CV"))
    y = np.arange(len(rows))[::-1]
    for ax, a, b, label_a, label_b, title in panels:
        for yi, r in zip(y, rows):
            ax.plot([r[a], r[b]], [yi, yi], color=LIGHT, lw=2, zorder=1)
        ax.scatter([r[a] for r in rows], y, s=40, color=ORANGE, zorder=3, label=label_a)
        ax.scatter([r[b] for r in rows], y, s=40, color=BLUE, zorder=3, label=label_b)
        for yi, r in zip(y, rows):
            ax.annotate(f"{r[a] - r[b]:+.1f}" if a == 1 else f"{r[b] - r[a]:+.1f}", (max(r[a], r[b]), yi), xytext=(8, 0),
                        textcoords="offset points", fontsize=7, color=MUTED, va="center")
        ax.set_title(title, fontsize=9, color=INK)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        style(ax, "Test Dice (%)", None)
        ax.set_xlim(50, 80)
    axes[0].set_yticks(y, [r[0] for r in rows])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def dataset_figure(path, bands=((1e3, 4e3), (4e3, 2e4), (2e4, 8e4), (8e4, 1e6))):
    """One image per magnification band, the one with the band's median labelled pore fraction, labels in aqua."""
    from src.data import list_samples, load_image, load_mask
    from src.summarize import magnifications
    from src.summarize_phase4 import AQUA
    mag, nm = magnifications(), {r["name"]: float(r["nm_per_px"]) for r in csv.DictReader(open(PROJECT_ROOT / "data" / "metadata.csv"))}
    samples = list_samples()
    fig, axes = plt.subplots(2, len(bands), figsize=(10.5, 4.6))
    for col, (lo, hi) in enumerate(bands):
        inside = [s for s in samples if lo <= mag[s["name"]] < hi]
        fractions = {s["name"]: load_mask(s["mask"]).mean() for s in inside}
        median = np.median(list(fractions.values()))
        s = min(inside, key=lambda s: (abs(fractions[s["name"]] - median), s["name"]))
        image, mask = load_image(s["image"]), load_mask(s["mask"])
        axes[0, col].imshow(image, cmap="gray")
        rgb = np.repeat((image / 255.0)[..., None], 3, axis=2)
        rgb[mask] = 0.45 * rgb[mask] + 0.55 * np.array(matplotlib.colors.to_rgb(AQUA))
        axes[1, col].imshow(rgb)
        axes[0, col].set_title(f"{s['name']}: ×{mag[s['name']]:,.0f}, {nm[s['name']]:.3g} nm/px\n"
                               f"{len(inside)} images in ×{lo / 1e3:g}k–{hi / 1e3:g}k", fontsize=8, color=INK)
        axes[1, col].set_title(f"labelled pores: {100 * fractions[s['name']]:.1f}% of the image", fontsize=8, color=MUTED)
        for ax in axes[:, col]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def overlap_figure(path, train_name="613", test_name="614"):
    """The paper's split puts 614 in test and 613, the same region at lower zoom, in training: SIFT matches
    consistent with the magnification ratio locate 614's field inside 613 (as src/splits.py does)."""
    import cv2
    from src.data import list_samples, load_image
    from src.summarize import magnifications
    mag = magnifications()
    by_name = {s["name"]: s for s in list_samples()}
    a, b = load_image(by_name[train_name]["image"]), load_image(by_name[test_name]["image"])
    sift = cv2.SIFT_create(nfeatures=2000)
    (kp_a, des_a), (kp_b, des_b) = sift.detectAndCompute(a, None), sift.detectAndCompute(b, None)
    # matched in src/splits.py's direction (lower name first), so the inlier count is data/overlap_pairs.csv's
    good = [m for m, n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_a, des_b, k=2) if m.distance < 0.75 * n.distance]
    src = np.float32([kp_a[m.queryIdx].pt for m in good])
    dst = np.float32([kp_b[m.trainIdx].pt for m in good])
    transform, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    inverse = cv2.invertAffineTransform(transform)  # test image -> training image
    h, w = b.shape
    corners = np.hstack([np.float32([[0, 0], [w, 0], [w, h], [0, h], [0, 0]]), np.ones((5, 1), np.float32)]) @ inverse.T
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    axes[0].imshow(a, cmap="gray")
    axes[0].plot(corners[:, 0], corners[:, 1], color=ORANGE, lw=1.6)
    axes[0].set_title(f"{train_name} (training image in the paper's split), ×{mag[train_name]:,.0f}", fontsize=8.5, color=INK)
    axes[1].imshow(b, cmap="gray")
    for side in ("left", "right", "top", "bottom"):
        axes[1].spines[side].set_color(ORANGE)
        axes[1].spines[side].set_linewidth(2)
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    axes[1].set_title(f"{test_name} (test image), ×{mag[test_name]:,.0f}: {int(inl.sum())} matched features",
                      fontsize=8.5, color=INK)
    axes[0].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    FIGURES.mkdir(exist_ok=True)
    data = accuracy_and_cost()
    pareto_figure(data, FIGURES / "paper_pareto.png")
    protocol_figure(FIGURES / "paper_protocol.png")
    dataset_figure(FIGURES / "paper_dataset.png")
    overlap_figure(FIGURES / "paper_overlap.png")
    print(f"tiny {data['native'][TINY]}, heavy {data['native'][HEAVY]}, INT8 {data['int8']}", flush=True)
    print("wrote results/figures/paper_{pareto,protocol,dataset,overlap}.png", flush=True)


if __name__ == "__main__":
    main()
