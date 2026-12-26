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

from batchgenerators.transforms.abstract_transforms import AbstractTransform


class MaskTransform(AbstractTransform):
    """Zero out padded voxels for modalities that used nonzero-mask normalization."""

    def __init__(self, use_mask):
        self.use_mask = use_mask

    def __call__(self, **batch):
        outside = batch["seg"][:, 0] < 0
        for channel in range(batch["data"].shape[1]):
            if self.use_mask[channel]:
                batch["data"][:, channel][outside] = 0
        return batch


class Convert3DTo2DTransform(AbstractTransform):
    """Apply the same in-plane spatial transform to all slices of a volume."""

    def __call__(self, **batch):
        for key in ("data", "seg"):
            array = batch[key]
            n, channels, depth, height, width = array.shape
            batch["shape_" + key] = (n, channels, depth)
            batch[key] = array.reshape(n, channels * depth, height, width)
        return batch


class Convert2DTo3DTransform(AbstractTransform):
    def __call__(self, **batch):
        for key in ("data", "seg"):
            array = batch[key]
            batch[key] = array.reshape(*batch.pop("shape_" + key), *array.shape[-2:])
        return batch
