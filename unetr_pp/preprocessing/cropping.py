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

from collections import OrderedDict

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_fill_holes, find_objects


def check_geometry(reference, image, case):
    if (
        reference.GetDimension() != 3
        or image.GetDimension() != 3
        or image.GetNumberOfComponentsPerPixel() != 1
    ):
        raise ValueError(f"{case} requires scalar 3D NIfTI volumes, one per channel.")
    if (
        reference.GetSize() != image.GetSize()
        or not np.allclose(reference.GetSpacing(), image.GetSpacing(), atol=1e-5)
        or not np.allclose(reference.GetOrigin(), image.GetOrigin(), atol=1e-4)
        or not np.allclose(reference.GetDirection(), image.GetDirection(), atol=1e-5)
    ):
        raise ValueError(f"Inconsistent image and label geometry for {case}.")


def load_case_from_list_of_files(data_files, seg_file=None):
    properties = OrderedDict()
    data_itk = [sitk.ReadImage(str(f)) for f in data_files]
    if len(data_itk) == 1 and data_itk[0].GetDimension() == 4:
        volume = data_itk[0]
        data_itk = [volume[:, :, :, i] for i in range(volume.GetSize()[3])]
    for image in data_itk:
        check_geometry(data_itk[0], image, data_files[0])

    properties["original_size_of_raw_data"] = np.array(data_itk[0].GetSize())[[2, 1, 0]]
    properties["original_spacing"] = np.array(data_itk[0].GetSpacing())[[2, 1, 0]]
    properties["list_of_data_files"] = data_files
    properties["seg_file"] = seg_file

    properties["itk_origin"] = data_itk[0].GetOrigin()
    properties["itk_spacing"] = data_itk[0].GetSpacing()
    properties["itk_direction"] = data_itk[0].GetDirection()

    data_npy = np.vstack([sitk.GetArrayFromImage(d)[None] for d in data_itk])
    if seg_file is not None:
        seg_itk = sitk.ReadImage(str(seg_file))
        check_geometry(data_itk[0], seg_itk, seg_file)
        seg_npy = sitk.GetArrayFromImage(seg_itk)[None].astype(np.float32)
    else:
        seg_npy = None
    return data_npy.astype(np.float32), seg_npy, properties


def crop_to_nonzero(data, seg=None):
    """Use one nonzero bounding box across modalities and mark padding with -1."""
    nonzero = binary_fill_holes(np.any(data != 0, axis=0))
    boxes = find_objects(nonzero, max_label=1)
    if not boxes or boxes[0] is None:
        raise ValueError("Cannot crop a volume with no nonzero voxels.")
    box = boxes[0]
    bounds = [[axis.start, axis.stop] for axis in box]
    mask = nonzero[box][None]
    data = data[(slice(None), *box)].copy()
    if seg is None:
        seg = np.where(mask, 0, -1)
    else:
        seg = seg[(slice(None), *box)].copy()
        seg[(seg == 0) & ~mask] = -1
    return data, seg, bounds


def crop_case(data_files, seg_file=None):
    """Preserve native coordinates for export after inference."""
    data, seg, properties = load_case_from_list_of_files(data_files, seg_file)
    data, seg, bbox = crop_to_nonzero(data, seg)
    properties["crop_bbox"] = bbox
    properties["classes"] = np.unique(seg)
    properties["size_after_cropping"] = data.shape[1:]
    return data, seg, properties
