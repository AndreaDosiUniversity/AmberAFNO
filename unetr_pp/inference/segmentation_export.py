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

import numpy as np
import SimpleITK as sitk

from unetr_pp.preprocessing.preprocessing import (
    low_resolution_axis,
    resample_data_or_seg,
)


def save_segmentation_nifti_from_softmax(probabilities, out_fname, properties, label_ids):
    """Restore the cropped probability map to native resolution before taking argmax."""
    axis = low_resolution_axis(
        properties["original_spacing"], properties["spacing_after_resampling"]
    )
    native = resample_data_or_seg(
        probabilities, properties["size_after_cropping"], False, axis, order=1
    )
    mask = np.asarray(label_ids, dtype=np.uint8)[native.argmax(0)]
    if properties.get("crop_bbox") is not None:
        full = np.zeros(properties["original_size_of_raw_data"], dtype=np.uint8)
        box = tuple(slice(lo, hi) for lo, hi in properties["crop_bbox"])
        full[box] = mask
        mask = full
    image = sitk.GetImageFromArray(mask)
    image.SetSpacing(properties["itk_spacing"])
    image.SetOrigin(properties["itk_origin"])
    image.SetDirection(properties["itk_direction"])
    sitk.WriteImage(image, str(out_fname))
