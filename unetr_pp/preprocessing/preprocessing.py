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

import pickle

import numpy as np
from batchgenerators.augmentations.utils import resize_segmentation
from scipy.ndimage import map_coordinates
from skimage.transform import resize

from unetr_pp.configuration import RESAMPLING_SEPARATE_Z_ANISO_THRESHOLD
from unetr_pp.preprocessing.cropping import crop_case


def low_resolution_axis(original_spacing, target_spacing):
    """Return the single coarse axis of an anisotropic grid, if one exists."""
    for spacing in (original_spacing, target_spacing):
        if np.max(spacing) / np.min(spacing) > RESAMPLING_SEPARATE_Z_ANISO_THRESHOLD:
            axes = np.flatnonzero(np.asarray(spacing) == np.max(spacing))
            return int(axes[0]) if len(axes) == 1 else None
    return None


def resample_data_or_seg(data, new_shape, is_seg, axis=None, order=3):
    """Resize one channel at a time, using nearest neighbors along a coarse axis."""
    shape = np.asarray(new_shape, dtype=int)
    if np.array_equal(data.shape[1:], shape):
        return data

    def resize_grid(volume, size):
        if is_seg:
            return resize_segmentation(volume, size, order)
        return resize(volume, size, order, mode="edge", anti_aliasing=False)

    output = np.empty((len(data), *shape), dtype=data.dtype)
    for channel, volume in enumerate(data):
        volume = volume.astype(float)
        if axis is None:
            output[channel] = resize_grid(volume, shape)
            continue
        plane_shape = np.delete(shape, axis)
        slices = np.moveaxis(volume, axis, 0)
        planes = np.stack([resize_grid(plane, plane_shape) for plane in slices], axis=axis)
        if len(slices) != shape[axis]:
            # Map pixel centers as in UNETR++, without allocating a dense 3D coordinate grid.
            scale = len(slices) / shape[axis]
            centers = scale * (np.arange(shape[axis]) + 0.5) - 0.5
            indices = map_coordinates(np.arange(len(slices)), [centers], order=0, mode="nearest")
            planes = np.take(planes, indices, axis=axis)
        output[channel] = planes
    return output


class GenericPreprocessor:
    """Apply the same spatial and intensity transforms to training and test images."""

    def __init__(
        self,
        normalization_scheme_per_modality,
        use_nonzero_mask,
        transpose_forward,
        intensityproperties=None,
    ):
        self.transpose_forward = transpose_forward
        self.intensityproperties = intensityproperties
        self.normalization_scheme_per_modality = normalization_scheme_per_modality
        self.use_nonzero_mask = use_nonzero_mask

    @staticmethod
    def load_cropped(cropped_output_dir, case_identifier):
        with np.load(cropped_output_dir / f"{case_identifier}.npz") as archive:
            all_data = archive["data"]
        data = all_data[:-1].astype(np.float32, copy=False)
        seg = all_data[-1:]
        with (cropped_output_dir / f"{case_identifier}.pkl").open("rb") as f:
            properties = pickle.load(f)
        return data, seg, properties

    def resample_and_normalize(self, data, target_spacing, properties, seg):
        """The plan stores target spacing in network order and source spacing in image order."""
        original = np.asarray(properties["original_spacing"])[self.transpose_forward]
        new_shape = np.maximum(1, np.rint(original / target_spacing * data.shape[1:]).astype(int))
        axis = low_resolution_axis(original, target_spacing)
        data[np.isnan(data)] = 0
        data = resample_data_or_seg(data, new_shape, False, axis, order=3)
        seg = resample_data_or_seg(seg, new_shape, True, axis, order=1)
        seg[seg < -1] = 0
        properties["size_after_resampling"] = data.shape[1:]
        properties["spacing_after_resampling"] = target_spacing
        if len(self.normalization_scheme_per_modality) != len(data):
            raise ValueError("Image channel count differs from the training plan.")
        for c, channel in enumerate(data):
            scheme = self.normalization_scheme_per_modality[c]
            if scheme in ("CT", "CT2"):
                stats = self.intensityproperties[c]
                low, high = stats["percentile_00_5"], stats["percentile_99_5"]
                if scheme == "CT":
                    mean, std = stats["mean"], stats["sd"]
                else:
                    values = channel[(channel > low) & (channel < high)]
                    mean, std = values.mean(), values.std()
                if not np.isfinite(std) or std <= 0:
                    raise ValueError("Invalid CT normalization statistics.")
                data[c] = (np.clip(channel, low, high) - mean) / std
                if self.use_nonzero_mask[c]:
                    data[c][seg[-1] < 0] = 0
            else:
                mask = (
                    seg[-1] >= 0 if self.use_nonzero_mask[c] else np.ones(channel.shape, dtype=bool)
                )
                values = channel[mask]
                channel[mask] = (values - values.mean()) / (values.std() + 1e-8)
                channel[~mask] = 0
        return data, seg, properties

    def _transform(self, data, seg, properties, target_spacing):
        axes = (0, *(i + 1 for i in self.transpose_forward))
        return self.resample_and_normalize(
            data.transpose(axes), target_spacing, properties, seg.transpose(axes)
        )

    def preprocess_test_case(self, data_files, target_spacing):
        return self._transform(*crop_case(data_files), target_spacing)

    def process_case(
        self, target_spacing, case_identifier, output_folder_stage, cropped_output_dir, all_classes
    ):
        cropped = self.load_cropped(cropped_output_dir, case_identifier)
        data, seg, properties = self._transform(*cropped, target_spacing)
        all_data = np.vstack((data, seg)).astype(np.float32)

        # Cache foreground locations for reproducible patch sampling.
        num_samples = 10000
        min_percent_coverage = 0.01  # at least 1% of the class voxels need to be selected, otherwise it may be too sparse
        rndst = np.random.RandomState(1234)
        class_locs = {}
        for c in all_classes:
            all_locs = np.argwhere(all_data[-1] == c)
            if len(all_locs) == 0:
                class_locs[c] = []
                continue
            target_num_samples = min(num_samples, len(all_locs))
            target_num_samples = max(
                target_num_samples, int(np.ceil(len(all_locs) * min_percent_coverage))
            )

            selected = all_locs[rndst.choice(len(all_locs), target_num_samples, replace=False)]
            class_locs[c] = selected
        properties["class_locations"] = class_locs

        np.savez_compressed(
            output_folder_stage / f"{case_identifier}.npz",
            data=all_data,
        )
        with (output_folder_stage / f"{case_identifier}.pkl").open("wb") as f:
            pickle.dump(properties, f)
