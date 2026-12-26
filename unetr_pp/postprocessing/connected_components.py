#    Copyright 2020 Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany
#
#    Licensed under the Apache License, Version 2.0 (the "License");
#    you may not use this file except in compliance with the License.
#    You may obtain a copy of the License at
#
#        http://www.apache.org/licenses/LICENSE-2.0
#
#    Unless required by applicable law or agreed to in writing, software
#    distributed under the License is distributed on an "AS IS" BASIS,
#    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#    See the License for the specific language governing permissions and
#    limitations under the License.
#    Modified for the AMBER-AFNO 3D pipeline.

"""Select the UNETR++ largest-component rules on validation masks only."""

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import label

from unetr_pp.preprocessing.cropping import check_geometry


def filter_components(mask, rules):
    """Apply the joint foreground rule first, followed by any per-class rules."""
    result = mask.copy()
    for rule in rules:
        region = np.isin(result, rule) if isinstance(rule, (tuple, list)) else result == rule
        components, count = label(region)
        if count > 1:
            sizes = np.bincount(components.ravel())
            # Retain tied largest components, as in the original implementation.
            result[region & (sizes[components] < sizes[1:].max())] = 0
    return result


def read_pair(raw, labels, case):
    pred = sitk.ReadImage(str(raw / f"{case}.nii.gz"))
    truth = sitk.ReadImage(str(labels / f"{case}.nii.gz"))
    check_geometry(truth, pred, case)
    return (
        sitk.GetArrayFromImage(pred),
        sitk.GetArrayFromImage(truth),
        np.asarray(truth.GetSpacing())[::-1],
    )


def _class_dice(mask, truth, classes):
    scores = []
    for c in classes:
        p, t = mask == c, truth == c
        denominator = p.sum() + t.sum()
        scores.append(2 * (p & t).sum() / denominator if denominator else np.nan)
    return scores


def _mean(values):
    values = np.asarray(values)
    count = np.isfinite(values).sum(axis=0)
    return np.divide(
        np.nansum(values, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0
    )


def determine_postprocessing(raw, labels, cases, classes):
    """Accept joint filtering if it improves any class without hurting another."""
    baseline, joint = [], []
    for case in cases:
        pred, truth, _ = read_pair(raw, labels, case)
        baseline.append(_class_dice(pred, truth, classes))
        joint.append(_class_dice(filter_components(pred, [classes]), truth, classes))
    before, after = _mean(baseline), _mean(joint)
    rules = []
    if (after > before).any() and not (after < before).any():
        rules.append(list(classes))
        before = after
    individual = []
    for case in cases:
        pred, truth, _ = read_pair(raw, labels, case)
        filtered = filter_components(pred, [*rules, *classes])
        individual.append(_class_dice(filtered, truth, classes))
    for c, improved in zip(classes, _mean(individual) > before):
        if improved:
            rules.append(int(c))
    return rules


def apply_postprocessing(raw, output, cases, rules):
    for case in cases:
        source = sitk.ReadImage(str(raw / f"{case}.nii.gz"))
        mask = filter_components(sitk.GetArrayFromImage(source), rules)
        image = sitk.GetImageFromArray(mask)
        image.CopyInformation(source)
        sitk.WriteImage(image, str(output / f"{case}.nii.gz"))
