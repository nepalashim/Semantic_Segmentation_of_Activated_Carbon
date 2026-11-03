import numpy as np
import pytest

from src.metrics import aggregate, boundary_f1, dice_iou, evaluate_pair, match_pores, psd_distance


def disk(shape, center, radius):
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius ** 2


def flat_masks(n_gt, pred_start, pred_stop, shape=(100, 200)):
    gt, pred = np.zeros(shape[0] * shape[1], bool), np.zeros(shape[0] * shape[1], bool)
    gt[:n_gt] = True
    pred[pred_start:pred_stop] = True
    return pred.reshape(shape), gt.reshape(shape)


def test_identical_masks_are_perfect():
    gt = disk((128, 128), (64, 64), 20) | disk((128, 128), (20, 20), 8)
    r = evaluate_pair(gt, gt)
    assert r["dice"] == r["iou"] == r["boundary_f1"] == 1.0
    assert r["pores_matched"] == r["pores_gt"] == 2
    assert r["psd_w1"] == 0.0 and r["porosity_pred"] == r["porosity_gt"]


def test_disjoint_masks_score_zero():
    r = evaluate_pair(disk((64, 64), (15, 15), 5), disk((64, 64), (45, 45), 5))
    assert r["dice"] == r["iou"] == 0.0 and r["pores_matched"] == 0


def test_both_empty_counts_as_perfect():
    empty = np.zeros((32, 32), bool)
    assert dice_iou(0, 0, 0) == (1.0, 1.0)
    assert evaluate_pair(empty, empty)["boundary_f1"] == 1.0


def test_dice_iou_identity():
    for tp, fp, fn in [(9000, 1000, 1000), (50, 100, 150), (1, 0, 7)]:
        dice, iou = dice_iou(tp, fp, fn)
        assert dice == pytest.approx(2 * iou / (1 + iou))


def test_per_image_mean_vs_pooled_worked_example():
    # Image A: TP 9000, FP 1000, FN 1000. Image B: TP 50, FP 100, FN 150.
    rows = [evaluate_pair(*flat_masks(10000, 1000, 11000)), evaluate_pair(*flat_masks(200, 150, 300))]
    assert (rows[0]["tp"], rows[0]["fp"], rows[0]["fn"]) == (9000, 1000, 1000)
    assert (rows[1]["tp"], rows[1]["fp"], rows[1]["fn"]) == (50, 100, 150)
    summary = aggregate(rows)
    assert summary["dice_mean"] == pytest.approx((0.9 + 100 / 350) / 2)  # 0.593
    assert summary["dice_pooled"] == pytest.approx(18100 / 20350)  # 0.889


def test_boundary_f1_tolerance():
    gt = disk((128, 128), (64, 64), 25)
    assert boundary_f1(disk((128, 128), (64, 65), 25), gt, tolerance=2) == 1.0
    assert boundary_f1(disk((128, 128), (64, 72), 25), gt, tolerance=2) < 0.6


def test_pore_matching_counts_missed_and_extra_pores():
    shape = (128, 128)
    a, b, c = disk(shape, (30, 30), 10), disk(shape, (90, 90), 10), disk(shape, (30, 100), 6)
    r = match_pores(pred=a | c, gt=a | b)
    assert r == {"pores_pred": 2, "pores_gt": 2, "pores_matched": 1}
    with pytest.raises(ValueError):
        match_pores(a, a, iou_threshold=0.3)


def test_psd_distance_is_log_scale():
    shape = (256, 256)
    gt = disk(shape, (64, 64), 10) | disk(shape, (180, 180), 10)
    pred = disk(shape, (64, 64), 20) | disk(shape, (180, 180), 20)
    assert psd_distance(pred, gt) == pytest.approx(np.log10(2), abs=0.01)
    assert np.isnan(psd_distance(np.zeros(shape, bool), gt))


def test_dice_matches_monai_on_binary_masks():
    monai_metrics = pytest.importorskip("monai.metrics")
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    preds = rng.random((4, 64, 64)) > 0.6
    gts = rng.random((4, 64, 64)) > 0.7
    ours = [evaluate_pair(p, g)["dice"] for p, g in zip(preds, gts)]
    theirs = monai_metrics.compute_dice(torch.tensor(preds[:, None]).float(), torch.tensor(gts[:, None]).float(),
                                        include_background=True)
    assert np.allclose(ours, theirs.numpy().ravel(), atol=1e-6)
