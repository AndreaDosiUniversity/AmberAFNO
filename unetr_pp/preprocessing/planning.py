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

"""Full-resolution subset of UNETR++ v2.1 planning, cropping and preprocessing."""

import json
import pickle
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import SimpleITK as sitk

from unetr_pp.configuration import (
    DATA_IDENTIFIER,
    PLAN_NAME,
    RESAMPLING_SEPARATE_Z_ANISO_THRESHOLD,
    read_split,
)
from unetr_pp.preprocessing.cropping import crop_case
from unetr_pp.preprocessing.preprocessing import GenericPreprocessor

# The original Synapse evaluation selects eight organs from the full label set.
SYNAPSE_IDS = (0, 1, 2, 3, 4, 6, 7, 8, 11)


def load_pickle(path):
    with open(path, "rb") as stream:
        return pickle.load(stream)


def save_pickle(value, path):
    with open(path, "wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)


def image_files(folder, channels):
    """Match complete modality groups by case ID, independently of file order."""
    cases = {}
    for path in sorted(Path(folder).glob("*.nii.gz")):
        if path.name.startswith("."):
            continue
        match = re.fullmatch(r"(.+)_(\d{4})\.nii\.gz", path.name)
        if match:
            case, index = match.groups()
            cases.setdefault(case, {})[int(index)] = str(path)
        else:
            # Decathlon archives also store one 3D or 4D file per case.
            case = path.name[:-7]
            reader = sitk.ImageFileReader()
            reader.SetFileName(str(path))
            reader.ReadImageInformation()
            size = reader.GetSize()
            if len(size) not in (3, 4) or (size[3] if len(size) == 4 else 1) != channels:
                raise ValueError(f"{path} must have {channels} modality channels.")
            cases.setdefault(case, {})[None] = str(path)
    if not cases:
        raise FileNotFoundError(f"No .nii.gz images in {folder}.")
    for case, files in cases.items():
        if None in files:
            if len(files) != 1:
                raise ValueError(f"Mixed split and unsplit images for {case}.")
            continue
        if sorted(files) != list(range(channels)):
            raise ValueError(
                f"{case} needs channels 0 through {channels - 1}, found {sorted(files)}."
            )
    return {case: [files[i] for i in sorted(files)] for case, files in cases.items()}


def label_ids(config, plans):
    """Select the native label IDs used for evaluation."""
    labels = set(map(int, plans.get("all_classes", range(1, plans["num_classes"] + 1))))
    labels.discard(0)
    if config.name == "synapse" and set(SYNAPSE_IDS[1:]) <= labels:
        return SYNAPSE_IDS
    if labels != set(range(1, config.classes)):
        raise ValueError(f"Unexpected {config.name} foreground label IDs {sorted(labels)}.")
    return tuple(range(config.classes))


def output_ids(config, plans):
    """Match the original trainer's num_classes + 1 and keep the native label order."""
    count = int(plans["num_classes"]) + 1
    selected = label_ids(config, plans)
    if count == len(selected):
        return selected
    if config.name == "synapse" and count == 14 and selected == SYNAPSE_IDS:
        return tuple(range(count))
    raise ValueError(f"Unexpected class count {count} in {config.name} plans.")


def get_target_spacing(spacings, sizes):
    """Apply the UNETR++ v2.1 anisotropy correction to median voxel spacing."""
    target = np.median(spacings, axis=0)
    size = np.median(sizes, axis=0)
    axis = int(np.argmax(target))
    other_spacing = np.delete(target, axis).max()
    threshold = RESAMPLING_SEPARATE_Z_ANISO_THRESHOLD
    if (
        target[axis] > threshold * other_spacing
        and size[axis] * threshold < np.delete(size, axis).min()
    ):
        low = np.percentile(np.asarray(spacings)[:, axis], 10)
        target[axis] = low if low >= other_spacing else other_spacing + 1e-5
    return target


def _crop(case, files, raw, cropped, classes, use_ct):
    label = raw / "labelsTr" / f"{case}.nii.gz"
    if not label.is_file():
        raise FileNotFoundError(label)
    data, seg, props = crop_case(files, str(label))
    unexpected = set(props["classes"]) - {-1, 0, *classes}
    if unexpected:
        raise ValueError(f"Unexpected label IDs for {case}: {sorted(unexpected)}")
    np.savez_compressed(cropped / f"{case}.npz", data=np.vstack((data, seg)))
    save_pickle(props, cropped / f"{case}.pkl")
    # UNETR++ estimates CT statistics from every tenth foreground voxel.
    voxels = data[0][seg[0] > 0][::10].copy() if use_ct else None
    return props, voxels


def _plan(config, modalities, classes, train):
    props, voxels = zip(*train)
    sizes = [p["size_after_cropping"] for p in props]
    spacings = [p["original_spacing"] for p in props]
    target = get_target_spacing(spacings, sizes)
    axis = int(np.argmax(target))
    forward = [axis] + [i for i in range(3) if i != axis]
    reduction = np.median(
        [np.prod(p["size_after_cropping"]) / np.prod(p["original_size_of_raw_data"]) for p in props]
    )
    schemes = {i: "CT" if name.upper() == "CT" else "nonCT" for i, name in modalities.items()}
    masks = {i: bool(scheme != "CT" and reduction < 0.75) for i, scheme in schemes.items()}
    intensity = None
    if "CT" in schemes.values():
        values = np.concatenate(voxels)
        if not values.size or not np.isfinite(values).all() or not values.std():
            raise ValueError("CT normalization requires nonconstant, finite foreground values.")
        intensity = {
            0: {
                "mean": values.mean(),
                "sd": values.std(),
                "percentile_00_5": np.percentile(values, 0.5),
                "percentile_99_5": np.percentile(values, 99.5),
            }
        }
    # The original 3D trainers read these UNETR++ v2.1 fields when restoring
    # their .model.pkl metadata, even for an AFNO encoder.
    first_pool = {"acdc": [1, 4, 4], "synapse": [2, 4, 4], "brats": [4, 4, 4]}
    pool_sizes = [first_pool[config.name], [2, 2, 2], [2, 2, 2]]
    return {
        "base_num_features": 32,
        "keep_only_largest_region": None,
        "min_region_size_per_class": None,
        "min_size_per_class": None,
        "num_modalities": config.channels,
        "modalities": modalities,
        "num_classes": len(classes),
        "all_classes": classes,
        "normalization_schemes": schemes,
        "use_mask_for_norm": masks,
        "transpose_forward": forward,
        "transpose_backward": np.argsort(forward).tolist(),
        "dataset_properties": {"intensityproperties": intensity},
        "data_identifier": DATA_IDENTIFIER,
        "preprocessor_name": "GenericPreprocessor",
        "num_stages": 1,
        "plans_per_stage": {
            0: {
                "pool_op_kernel_sizes": pool_sizes,
                "num_pool_per_axis": (np.asarray(pool_sizes) > 1).sum(axis=0).tolist(),
                "current_spacing": target[forward],
                "patch_size": np.asarray(config.patch),
                "batch_size": config.batch_size,
                "do_dummy_2D_data_aug": max(config.patch) / config.patch[0] > 3,
            }
        },
    }


def preprocessor(plans):
    if plans.get("preprocessor_name") not in (None, "GenericPreprocessor"):
        raise ValueError(f"Unsupported 3D preprocessor {plans['preprocessor_name']}.")
    return GenericPreprocessor(
        plans["normalization_schemes"],
        plans["use_mask_for_norm"],
        plans["transpose_forward"],
        plans["dataset_properties"]["intensityproperties"],
    )


def read_plan(paths, plan_path=None):
    """Use the highest resolution in both single-stage and original multi-stage plans."""
    path = plan_path or paths.prepared / PLAN_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run preprocess or extract the UNETR++ archive.")
    plans = load_pickle(path)
    if path.name.endswith(".model.pkl"):
        if plans.get("name") != paths.experiment.trainer:
            raise ValueError(f"{path} does not describe {paths.experiment.trainer}.")
        plans = plans["plans"]
    if plans["num_modalities"] != paths.experiment.channels:
        raise ValueError(f"Channel count in {path} does not match {paths.experiment.name}.")
    output_ids(paths.experiment, plans)
    stage = max(plans["plans_per_stage"])
    # Apply the preset in memory and leave the downloaded plans unchanged.
    plans["plans_per_stage"][stage].update(
        patch_size=np.asarray(paths.experiment.patch), batch_size=paths.experiment.batch_size
    )
    return (
        plans,
        plans["plans_per_stage"][stage],
        paths.prepared / f"{plans['data_identifier']}_stage{stage}",
    )


def preprocess(paths, split_path=None, workers=1):
    """Build fresh plans without changing an existing preprocessed archive."""
    raw, destination = paths.source("imagesTr"), paths.prepared
    if destination.exists():
        raise FileExistsError(
            f"{destination} already exists. Use it for training or choose a fresh data root."
        )
    config = paths.experiment
    split = read_split(config, split_path)
    cases = split["train"] + split["val"]
    metadata = json.loads((raw / "dataset.json").read_text())
    modalities = {int(i): name for i, name in metadata["modality"].items()}
    if set(modalities) != set(range(config.channels)):
        raise ValueError(f"Expected {config.channels} zero-based modality IDs in dataset.json.")
    ct = config.name == "synapse"
    if ct != (modalities[0].upper() == "CT") or any(
        name.upper() == "CT" for i, name in modalities.items() if i
    ):
        raise ValueError("Only Synapse should specify CT as its input modality.")
    classes = sorted(int(i) for i in metadata["labels"] if int(i) > 0)
    output_ids(config, {"num_classes": len(classes), "all_classes": classes})
    images = image_files(raw / "imagesTr", config.channels)
    missing = set(cases) - images.keys()
    if missing:
        raise ValueError(
            f"Missing {len(missing)} split cases in imagesTr, including {sorted(missing)[:3]}."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp, ThreadPoolExecutor(workers) as pool:
        cropped, output = Path(temp) / "cropped", Path(temp) / "prepared"
        cropped.mkdir()
        output.mkdir()
        print(f"Cropping {len(cases)} labeled volumes.")

        def crop_one(case):
            return _crop(case, images[case], raw, cropped, classes, ct and case in split["train"])

        stats = list(pool.map(crop_one, cases))
        plans = _plan(config, modalities, classes, stats[: len(split["train"])])
        processor = preprocessor(plans)
        stage = output / f"{DATA_IDENTIFIER}_stage0"
        stage.mkdir()
        gt = output / "gt_segmentations"
        gt.mkdir()
        spacing = plans["plans_per_stage"][0]["current_spacing"]
        print(f"Resampling and normalizing at {spacing} mm.")

        def process(case):
            processor.process_case(spacing, case, stage, cropped, classes)
            shutil.copyfile(raw / "labelsTr" / f"{case}.nii.gz", gt / f"{case}.nii.gz")

        for _ in pool.map(process, cases):
            pass
        save_pickle(plans, output / PLAN_NAME)
        (output / "split.json").write_text(json.dumps(split, indent=2) + "\n")
        shutil.copyfile(raw / "dataset.json", output / "dataset.json")
        output.rename(destination)
    print(f"Prepared data saved in {destination}")
