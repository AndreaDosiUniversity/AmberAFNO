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

"""Single-model 3D sliding windows with UNETR++ padding, mirroring and blending."""

from functools import lru_cache
from itertools import product

import numpy as np
import torch
from batchgenerators.augmentations.utils import pad_nd_image
from scipy.ndimage import gaussian_filter

from unetr_pp.configuration import OVERLAP


@lru_cache(maxsize=3)
def gaussian_weight(patch):
    impulse = np.zeros(patch)
    impulse[tuple(size // 2 for size in patch)] = 1
    weight = gaussian_filter(impulse, np.array(patch) / 8, mode="constant")
    weight = (weight / weight.max()).astype(np.float32)
    weight[weight == 0] = weight[weight > 0].min()
    return weight


def window_starts(size, patch):
    """Cover both boundaries, redistributing intermediate steps evenly."""
    distance = size - patch
    steps = int(np.ceil(distance / (patch * (1 - OVERLAP))))
    return np.linspace(0, distance, steps + 1).round().astype(int)


@torch.inference_mode()
def predict_volume(model, image, config, device, mirror):
    if image.ndim != 4 or image.shape[0] != config.channels:
        raise ValueError(f"Expected {config.channels} input channels and three spatial dimensions.")
    model.eval()
    patch = config.patch
    data, original = pad_nd_image(image, patch, mode="constant", return_slicer=True)
    shape = data.shape[1:]
    starts = [window_starts(size, width) for size, width in zip(shape, patch)]
    weights = gaussian_weight(patch) if any(len(axis) > 1 for axis in starts) else 1.0
    classes = getattr(model, "num_classes", config.classes)
    probabilities = np.zeros((classes, *shape), dtype=np.float32)
    normalizer = np.zeros(shape, dtype=np.float32)
    axes = (
        [
            tuple(i + 2 for i, flip in enumerate(flags) if flip)
            for flags in product([False, True], repeat=3)
        ]
        if mirror
        else [()]
    )
    for start in product(*starts):
        box = tuple(slice(a, a + size) for a, size in zip(start, patch))
        tile = (
            torch.from_numpy(np.array(data[(slice(None), *box)], dtype=np.float32, copy=True))
            .unsqueeze(0)
            .to(device)
        )
        total = 0
        for dims in axes:
            logits = model(tile.flip(dims) if dims else tile)
            prediction = logits.softmax(1)
            total = total + (prediction.flip(dims) if dims else prediction)
        probabilities[(slice(None), *box)] += (total[0] / len(axes)).cpu().numpy() * weights
        normalizer[box] += weights
    probabilities /= normalizer
    return probabilities[(slice(None), *original[1:])]
