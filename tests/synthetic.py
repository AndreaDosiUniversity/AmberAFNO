"""Small, synthetic 3D images for exercising the complete pipeline."""

import json

import numpy as np
import SimpleITK as sitk


def write_case(folder, case, config, index, test=False):
    rng = np.random.default_rng(index)
    shape = (9, 17, 19)
    z, y, x = np.indices(shape)
    inside = (z > 0) & (y > 1) & (x > 0) & (x < 18)
    image_folder = folder / ("imagesTs" if test else "imagesTr")
    label_folder = folder / ("labelsTs" if test else "labelsTr")
    image_folder.mkdir(exist_ok=True, parents=True)
    label_folder.mkdir(exist_ok=True, parents=True)

    def save(array, path):
        image = sitk.GetImageFromArray(array)
        image.SetSpacing((1.1 + 0.1 * index, 1.4, 6.0 if config.name == "acdc" else 1.3))
        image.SetOrigin((-10.0, 3.5, 2.0))
        image.SetDirection((0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(image, str(path))

    for channel in range(config.channels):
        data = (rng.standard_normal(shape) * inside).astype(np.float32)
        save(data, image_folder / f"{case}_{channel:04d}.nii.gz")
    labels = ((x // 2 + y // 3) % config.classes * inside).astype(np.uint8)
    if config.name == "synapse":
        labels = np.asarray([0, 1, 2, 3, 4, 6, 7, 8, 11], dtype=np.uint8)[labels]
    save(labels, label_folder / f"{case}.nii.gz")


def write_dataset(paths):
    config = paths.experiment
    for i, case in enumerate(("train_1", "train_2", "val", "test")):
        write_case(paths.raw, case, config, i, test=case == "test")
    split = paths.data / "example.json"
    split.write_text(json.dumps({"train": ["train_1", "train_2"], "val": ["val"]}))
    (paths.raw / "dataset.json").write_text(
        json.dumps(
            {
                "modality": {
                    str(i): "CT" if config.name == "synapse" else "MR"
                    for i in range(config.channels)
                },
                "labels": {
                    str(i): str(i)
                    for i in range(14 if config.name == "synapse" else config.classes)
                },
            }
        )
    )
    return split
