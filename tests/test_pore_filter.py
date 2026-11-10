import numpy as np
import pytest
from PIL import Image

from src.pore_filter import COUNT_ERROR, DICE, GT, MATCHED, PRED, cross_fit, pooled_f1, remove_small, score_image


def test_remove_small_keeps_only_large_components():
    mask = np.zeros((20, 20), bool)
    mask[1, 1] = True
    mask[5:9, 5:9] = True
    assert (remove_small(mask, 0) == mask).all()
    kept = remove_small(mask, 16)
    assert not kept[1, 1] and kept[5:9, 5:9].all() and kept.sum() == 16
    assert not remove_small(mask, 17).any()


def test_score_image_filtering_removes_a_false_speck(tmp_path):
    gt = np.zeros((20, 20), bool)
    gt[5:9, 5:9] = True
    pred = gt.copy()
    pred[1, 1] = True
    path = tmp_path / "pred.png"
    Image.fromarray(pred).save(path)
    raw, filtered = score_image(path, gt, min_areas=(0, 4))
    assert raw[PRED] == 2 and filtered[PRED] == 1
    assert raw[COUNT_ERROR] == 1 and filtered[COUNT_ERROR] == 0
    assert raw[DICE] < 1 == filtered[DICE]


def scores_with_f1(matched, predicted):
    """A row per image, with 10 true pores per image."""
    row = np.zeros(6)
    row[[PRED, GT, MATCHED]] = predicted, 10, matched
    return row


def test_pooled_f1():
    assert pooled_f1(np.stack([scores_with_f1(5, 10), scores_with_f1(5, 10)])) == pytest.approx(0.5)
    assert pooled_f1(np.zeros((2, 6))) == 0.0


def test_cross_fit_does_not_let_a_fold_pick_its_own_area():
    # Area 0 looks best on fold 0's images, area 1 on fold 1's: each fold must get the other's choice.
    fold0 = np.stack([scores_with_f1(9, 10), scores_with_f1(1, 10)])
    fold1 = np.stack([scores_with_f1(1, 10), scores_with_f1(9, 10)])
    scores = np.stack([fold0, fold1])  # images, areas, columns
    held, picks = cross_fit(scores, np.array([0, 1]))
    assert picks == [1, 0]
    assert held[:, MATCHED].tolist() == [1, 1]
