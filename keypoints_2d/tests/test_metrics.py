import numpy as np
import pytest

from keypoints_2d.coco import flip_indices
from keypoints_2d.metrics import add_ap, bootstrap_ci, consistency, metric_keys, oks, per_image_stats, ratio

KEYS = metric_keys()


def make_gt(seed=0):
    rng = np.random.default_rng(seed)
    # a vaguely person-shaped layout inside a 512x1024 frame
    base = np.array(
        [[256, 120], [266, 110], [246, 110], [280, 118], [232, 118], [310, 220], [200, 220], [330, 330],
         [180, 330], [335, 430], [175, 430], [290, 480], [220, 480], [285, 680], [225, 680], [285, 900], [225, 900]],
        dtype=float,
    )
    return base + rng.normal(0, 2, base.shape)


BBOX = np.array([150.0, 80.0, 220.0, 860.0])
AREA = BBOX[2] * BBOX[3]
VIS = np.ones(17, bool)


def stats(pred, vis=VIS, failed=False):
    num, den = per_image_stats(pred, make_gt(), vis, BBOX, AREA, failed)
    return add_ap(dict(zip(KEYS, ratio(num, den))))


def test_perfect_prediction():
    s = stats(make_gt())
    assert s["oks"] == pytest.approx(1.0)
    assert s["ap"] == pytest.approx(1.0)
    assert s["pck@0.05"] == pytest.approx(1.0)
    assert s["lr_swap"] == 0.0
    assert s["missing"] == 0.0
    assert s["mpjpe_px"] == pytest.approx(0.0)


def test_left_right_swapped():
    pred = make_gt()[flip_indices()]
    s = stats(pred)
    assert s["lr_swap"] == pytest.approx(1.0)
    assert s["oks"] < 0.9


def test_noise_monotonic():
    rng = np.random.default_rng(1)
    gt = make_gt()
    oks_vals = [oks(gt + rng.normal(0, sigma, gt.shape), gt, VIS, AREA) for sigma in (2, 10, 30, 80)]
    assert all(a > b for a, b in zip(oks_vals, oks_vals[1:]))


def test_missing_counts_as_error():
    pred = make_gt()
    pred[:5] = np.nan
    s = stats(pred)
    assert s["missing"] == pytest.approx(5 / 17)
    assert s["pck@0.2"] == pytest.approx(12 / 17)
    assert s["oks"] == pytest.approx(12 / 17)


def test_invisible_gt_not_scored():
    vis = VIS.copy()
    vis[0] = False
    pred = make_gt()
    pred[0] = [0, 0]  # wildly wrong but unscored
    s = stats(pred, vis=vis)
    assert s["oks"] == pytest.approx(1.0)
    assert s[f"pck@0.1/nose"] != s[f"pck@0.1/nose"]  # NaN: no scored instances


def test_parse_fail_flag():
    s = stats(np.full((17, 2), np.nan), failed=True)
    assert s["parse_fail"] == 1.0
    assert s["oks"] == 0.0


def test_identical_runs_have_zero_std_and_spread():
    gt = make_gt()
    pred = gt + 5.0
    num, den = per_image_stats(pred, gt, VIS, BBOX, AREA)
    R, N = 3, 4
    nums = np.broadcast_to(num, (R, N, len(num))).copy()
    dens = np.broadcast_to(den, (R, N, len(den))).copy()
    per_run = [ratio(nums[r], dens[r]) for r in range(R)]
    assert np.nanstd(np.stack(per_run), axis=0).max() == pytest.approx(0.0)
    preds = np.broadcast_to(pred, (R, N, 17, 2)).copy()
    c = consistency(preds, np.ones((N, 17), bool))
    assert c["spread_px"] == pytest.approx(0.0)
    assert c["null_flip"] == 0.0


def test_consistency_detects_variation():
    gt = make_gt()
    preds = np.stack([gt, gt + [3.0, 4.0]])[:, None]  # (2, 1, 17, 2)
    preds[1, 0, 0] = np.nan
    c = consistency(preds, np.ones((1, 17), bool))
    assert c["spread_px"] == pytest.approx(2.5)  # each run 2.5px from centroid
    assert c["null_flip"] == pytest.approx(1 / 17)


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(0)
    gt = make_gt()
    R, N = 2, 40
    nums, dens = [], []
    for _ in range(R * N):
        n, d = per_image_stats(gt + rng.normal(0, 15, gt.shape), gt, VIS, BBOX, AREA)
        nums.append(n)
        dens.append(d)
    num = np.stack(nums).reshape(R, N, -1)
    den = np.stack(dens).reshape(R, N, -1)
    point = ratio(num, den)
    lo, hi, ap_ci = bootstrap_ci(num, den, n_samples=500, seed=0, keys=KEYS)
    j = KEYS.index("oks")
    assert lo[j] <= point[j] <= hi[j]
    assert lo[j] < hi[j]
    assert ap_ci[0] <= ap_ci[1]
