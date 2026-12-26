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

"""UNETR++ 3D foreground sampling and the moreDA augmentation sequence."""

import numpy as np
from batchgenerators.augmentations.utils import rotate_coords_2d, rotate_coords_3d
from batchgenerators.dataloading.data_loader import SlimDataLoaderBase
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import (
    SingleThreadedAugmenter,
)
from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.color_transforms import (
    BrightnessMultiplicativeTransform,
    ContrastAugmentationTransform,
    GammaTransform,
)
from batchgenerators.transforms.noise_transforms import (
    GaussianBlurTransform,
    GaussianNoiseTransform,
)
from batchgenerators.transforms.resample_transforms import (
    SimulateLowResolutionTransform,
)
from batchgenerators.transforms.spatial_transforms import (
    MirrorTransform,
    SpatialTransform,
)
from batchgenerators.transforms.utility_transforms import (
    RemoveLabelTransform,
)

from unetr_pp.preprocessing.planning import load_pickle, output_ids
from unetr_pp.training.transforms import (
    Convert2DTo3DTransform,
    Convert3DTo2DTransform,
    MaskTransform,
)


def load_volume(folder, case):
    cache = folder / f"{case}.npy"
    if cache.is_file():
        return np.load(cache, mmap_mode="r")
    with np.load(folder / f"{case}.npz") as archive:
        return archive["data"]


def prepare_cases(folder, split, compressed):
    """Check all case files before starting workers and optionally cache arrays for memory mapping."""
    cases = split["train"] + split["val"]
    missing = [
        case
        for case in cases
        if not (folder / f"{case}.pkl").is_file()
        or not any((folder / f"{case}.{ext}").is_file() for ext in ("npz", "npy"))
    ]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} split cases missing in {folder}, including {missing[:3]}."
        )
    if compressed:
        return
    for case in cases:
        cache = folder / f"{case}.npy"
        if not cache.exists():
            temp = cache.with_suffix(".npy.tmp")
            with temp.open("wb") as stream:
                np.save(stream, load_volume(folder, case))
            temp.replace(cache)


def generator_patch(patch, in_plane):
    """Allow space for rotation and scaling before cropping to the network input."""
    axes = np.array(patch[1:] if in_plane else patch)
    if in_plane:
        rotations = [rotate_coords_2d(axes, np.pi / 2)]
    else:
        rotations = [rotate_coords_3d(axes, *angles) for angles in np.eye(3) * np.pi / 6]
    size = (np.abs(np.vstack([axes, *rotations])).max(axis=0) / 0.85).astype(int)
    return np.r_[patch[0], size] if in_plane else size


class DataLoader3D(SlimDataLoaderBase):
    def __init__(self, folder, keys, config, ids, patch):
        super().__init__(keys, config.batch_size, None)
        self.folder = folder
        self.config = config
        self.ids = ids
        self.patch = np.array(patch)
        self.padding = self.patch - np.array(config.patch)
        self.locations = {
            case: load_pickle(folder / f"{case}.pkl").get("class_locations", {}) for case in keys
        }

    def _sample(self, case, force_foreground):
        array = load_volume(self.folder, case)
        if array.ndim != 4 or array.shape[0] != self.config.channels + 1:
            raise ValueError(
                f"{case} must contain all image channels followed by one segmentation."
            )
        shape = np.array(array.shape[1:])
        padding = np.maximum(self.padding, self.patch - shape)
        lower = -padding // 2
        upper = shape + (padding + 1) // 2 - self.patch
        locations = self.locations[case]
        present = [k for k in self.ids[1:] if len(locations.get(k, []))]
        if force_foreground and present:
            coords = locations[np.random.choice(present)]
            voxel = np.asarray(coords[np.random.randint(len(coords))])[-3:]
            start = np.maximum(lower, voxel - self.patch // 2)
        else:
            start = np.random.randint(lower, upper + 1)
        end = start + self.patch
        box = tuple(slice(a, b) for a, b in zip(np.maximum(start, 0), np.minimum(end, shape)))
        pads = [(0, 0), *zip(np.maximum(-start, 0), np.maximum(end - shape, 0))]
        # Keep the original label IDs until after foreground sampling.
        cropped = array[(slice(None), *box)]
        data = np.pad(cropped[:-1], pads, mode="constant")
        target = np.pad(cropped[-1:], pads, mode="constant", constant_values=-1)
        if self.ids != tuple(range(len(self.ids))):
            mapped = np.zeros_like(target)
            mapped[target < 0] = -1
            for index, label in enumerate(self.ids[1:], 1):
                mapped[target == label] = index
            target = mapped
        return data, target

    def generate_train_batch(self):
        image = np.empty((self.batch_size, self.config.channels, *self.patch), dtype=np.float32)
        target = np.empty((self.batch_size, 1, *self.patch), dtype=np.float32)
        random_samples = round(self.batch_size * (1 - 0.33))
        for index, case in enumerate(np.random.choice(self._data, self.batch_size)):
            image[index], target[index] = self._sample(case, index >= random_samples)
        return {"data": image, "seg": target}


def training_transforms(patch, in_plane, use_mask):
    angle = np.pi / 6
    transforms = [Convert3DTo2DTransform()] if in_plane else []
    transforms.append(
        SpatialTransform(
            patch[1:] if in_plane else patch,
            patch_center_dist_from_border=None,
            do_elastic_deform=False,
            do_rotation=True,
            angle_x=(-np.pi, np.pi) if in_plane else (-angle, angle),
            angle_y=(-angle, angle),
            angle_z=(-angle, angle),
            do_scale=True,
            scale=(0.7, 1.4),
            border_mode_data="constant",
            border_cval_data=0,
            order_data=3,
            border_mode_seg="constant",
            border_cval_seg=-1,
            order_seg=1,
            random_crop=False,
            p_scale_per_sample=0.2,
            p_rot_per_sample=0.2,
        )
    )
    if in_plane:
        transforms.append(Convert2DTo3DTransform())
    transforms.extend(
        [
            GaussianNoiseTransform(p_per_sample=0.1),
            GaussianBlurTransform(
                (0.5, 1.0), different_sigma_per_channel=True, p_per_sample=0.2, p_per_channel=0.5
            ),
            BrightnessMultiplicativeTransform((0.75, 1.25), p_per_sample=0.15),
            ContrastAugmentationTransform(p_per_sample=0.15),
            SimulateLowResolutionTransform(
                zoom_range=(0.5, 1),
                per_channel=True,
                p_per_channel=0.5,
                order_downsample=0,
                order_upsample=3,
                p_per_sample=0.25,
                ignore_axes=(0,) if in_plane else None,
            ),
            GammaTransform((0.7, 1.5), True, True, retain_stats=True, p_per_sample=0.1),
            GammaTransform((0.7, 1.5), False, True, retain_stats=True, p_per_sample=0.3),
            MirrorTransform((0, 1, 2)),
            MaskTransform(use_mask),
        ]
    )
    return transforms


def make_generator(config, plans, stage, folder, cases, training, workers):
    in_plane = stage["do_dummy_2D_data_aug"]
    size = generator_patch(config.patch, in_plane) if training else config.patch
    loader = DataLoader3D(folder, cases, config, output_ids(config, plans), size)
    transforms = (
        training_transforms(config.patch, in_plane, plans["use_mask_for_norm"]) if training else []
    )
    transform = Compose([*transforms, RemoveLabelTransform(-1, 0)])
    if not workers:
        return SingleThreadedAugmenter(loader, transform)
    count = workers if training else max(1, workers // 2)
    return MultiThreadedAugmenter(
        loader,
        transform,
        count,
        num_cached_per_queue=2,
        seeds=np.random.randint(0, 100000, size=count),
    )
