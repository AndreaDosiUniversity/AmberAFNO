"""Case-matched overlap and boundary metrics in native physical space."""

import json

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from unetr_pp.postprocessing.connected_components import read_pair


def regions(config, ids):
    if config.name == "brats":
        return {"WT": (1, 2, 3), "ET": (3,), "TC": (2, 3)}
    names = (
        ("RV", "MYO", "LV")
        if config.name == "acdc"
        else (
            "spleen",
            "right_kidney",
            "left_kidney",
            "gallbladder",
            "liver",
            "stomach",
            "aorta",
            "pancreas",
        )
    )
    return {name: (i,) for name, i in zip(names, ids[1:], strict=True)}


def dice(pred, truth):
    total = int(pred.sum() + truth.sum())
    return float(2 * (pred & truth).sum() / total) if total else 1.0


def hd95(pred, truth, spacing):
    """Equation 9 takes the larger of the two directed 95th percentiles."""
    if not pred.any() or not truth.any():
        return None

    def surface(mask):
        return np.argwhere(mask ^ binary_erosion(mask)) * spacing

    def directed(a, b):
        return np.percentile(cKDTree(b).query(a)[0], 95)

    a, b = surface(pred), surface(truth)
    return float(max(directed(a, b), directed(b, a)))


def _mean(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def evaluate(folder, labels, cases, config, ids):
    scores = {}
    groups = regions(config, ids)
    for case in cases:
        pred, truth, spacing = read_pair(folder, labels, case)
        scores[case] = {}
        for name, region in groups.items():
            p, t = np.isin(pred, region), np.isin(truth, region)
            scores[case][name] = {"dice": dice(p, t)}
            if config.name != "acdc":
                scores[case][name]["hd95_mm"] = hd95(p, t, spacing)
    metrics = ["dice"] if config.name == "acdc" else ["dice", "hd95_mm"]
    by_region = {
        region: {
            metric: _mean(scores[case][region][metric] for case in cases) for metric in metrics
        }
        for region in groups
    }
    overall = {key: _mean(result[key] for result in by_region.values()) for key in metrics}
    summary = {"mean": overall, "regions": by_region, "cases": scores}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"{folder}  mean Dice {overall['dice']:.5f}")
    return summary
