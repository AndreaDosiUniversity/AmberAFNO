"""Validation learns postprocessing. Test inference only reuses saved decisions."""

import json
from pathlib import Path

import numpy as np

from unetr_pp.inference.metrics import evaluate
from unetr_pp.inference.segmentation_export import save_segmentation_nifti_from_softmax
from unetr_pp.inference.sliding_window import predict_volume
from unetr_pp.postprocessing.connected_components import (
    apply_postprocessing,
    determine_postprocessing,
)
from unetr_pp.preprocessing.planning import (
    image_files,
    label_ids,
    load_pickle,
    output_ids,
    preprocessor,
)
from unetr_pp.training.checkpoints import CHECKPOINTS, fingerprint
from unetr_pp.training.data import load_volume
from unetr_pp.training.trainer import load_trainer


def _directories(base, cases):
    raw, final = base / "raw", base / "postprocessed"
    names = {f"{case}.nii.gz" for case in cases}
    for path in (raw, final):
        path.mkdir(parents=True, exist_ok=True)
        if any(f.name not in names for f in path.glob("*.nii.gz")):
            raise FileExistsError(f"Unrelated masks in {path}. Choose a separate output directory.")
    return raw, final


def _check_labels(folder, cases):
    missing = [case for case in cases if not (folder / f"{case}.nii.gz").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing labels in {folder}, including {missing[:3]}.")


def _export(model, config, device, mirror, plans, volume, props, path, save_softmax=False):
    probs = predict_volume(model, volume, config, device, mirror)
    native = probs.transpose((0, *(axis + 1 for axis in plans["transpose_backward"])))
    save_segmentation_nifti_from_softmax(native, path, props, output_ids(config, plans))
    if save_softmax:
        np.savez_compressed(
            path.with_suffix("").with_suffix(".npz"), softmax=native.astype(np.float16)
        )


def validate(
    trainer,
    mirror=True,
    save_softmax=False,
    folder_name="validation_raw",
    postprocess=True,
    overwrite=True,
):
    paths, config, checkpoint = trainer.paths, trainer.config, trainer.checkpoint
    cases = trainer.split["val"]
    plans, folder = trainer.plans, trainer.folder
    if not folder_name or Path(folder_name).name != folder_name or folder_name in {".", ".."}:
        raise ValueError("Provide one validation folder name.")
    labels = paths.prepared / "gt_segmentations"
    if not labels.is_dir():
        labels = paths.source("labelsTr") / "labelsTr"
    _check_labels(labels, cases)
    base = paths.run / checkpoint
    destination = "validation" if folder_name == "validation_raw" else folder_name
    raw, final = _directories(base / destination, cases)
    ids = label_ids(config, plans)
    settings_path = base / "postprocessing.json"
    weights = fingerprint(paths.run / CHECKPOINTS[checkpoint])
    if not overwrite and any(raw.glob("*.nii.gz")):
        previous = json.loads(settings_path.read_text()) if settings_path.is_file() else {}
        if previous.get("weights") != weights or previous.get("mirror") != mirror:
            raise ValueError("Cannot reuse predictions from a different validation run.")
    for index, case in enumerate(cases, 1):
        output = raw / f"{case}.nii.gz"
        if not overwrite and output.exists():
            continue
        print(f"Validating {case} ({index}/{len(cases)})")
        volume = load_volume(folder, case)[:-1]
        props = load_pickle(folder / f"{case}.pkl")
        _export(
            trainer.network,
            config,
            trainer.device,
            mirror,
            plans,
            volume,
            props,
            output,
            save_softmax,
        )
    evaluate(raw, labels, cases, config, ids)
    if not postprocess:
        return
    rules = determine_postprocessing(raw, labels, cases, ids[1:])
    apply_postprocessing(raw, final, cases, rules)
    evaluate(final, labels, cases, config, ids)
    settings = {
        "weights": weights,
        "epoch": trainer.epoch,
        "mirror": mirror,
        "for_which_classes": rules,
        "min_valid_object_sizes": "None",
    }
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Saved postprocessing for epoch {trainer.epoch} in {base}.")


def _test_settings(path, trainer, allow_original):
    """Use a matching validation record or an explicitly supplied UNETR++ rules file."""
    settings = json.loads(path.read_text())
    if (
        not isinstance(settings, dict)
        or "for_which_classes" not in settings
        or not isinstance(settings["for_which_classes"], list)
    ):
        raise ValueError(f"Invalid UNETR++ postprocessing file {path}.")
    if settings.get("min_valid_object_sizes") not in (None, "None", "{}", {}):
        raise ValueError(
            "This file requires size thresholds. Run validation to select component filters."
        )
    name = trainer.checkpoint
    verify = "weights" in settings or "epoch" in settings or not allow_original
    if verify and (
        settings.get("epoch") != trainer.epoch
        or settings.get("weights") != fingerprint(trainer.paths.run / CHECKPOINTS[name])
    ):
        raise ValueError(f"Checkpoint changed. Run validate again with --checkpoint {name}.")
    # Legacy files record component filters alone. Original inference uses mirroring.
    ids = output_ids(trainer.config, trainer.plans)[1:]
    for rule in settings["for_which_classes"]:
        group = rule if isinstance(rule, list) else [rule]
        if not group or any(type(label) is not int or label not in ids for label in group):
            raise ValueError(f"Invalid component filter {rule} for {trainer.config.name}.")
    return settings.get("mirror", True), settings["for_which_classes"]


def predict_test(
    paths,
    device,
    checkpoint="best",
    input_dir=None,
    output_dir=None,
    labels=None,
    postprocessing=None,
):
    config = paths.experiment
    base = paths.run / checkpoint
    pp_path = Path(postprocessing) if postprocessing else base / "postprocessing.json"
    if not pp_path.is_file():
        raise FileNotFoundError(
            f"Missing {pp_path}. Run python -m unetr_pp validate {config.name} "
            f"--checkpoint {checkpoint} to select component filters."
        )
    trainer = load_trainer(paths, checkpoint, device)
    mirror, rules = _test_settings(pp_path, trainer, postprocessing is not None)
    plans, stage = trainer.plans, trainer.stage_plan
    processor = preprocessor(plans)
    input_dir = Path(input_dir or paths.source("imagesTs") / "imagesTs")
    images = image_files(input_dir, config.channels)
    cases = sorted(images)
    if labels:
        _check_labels(labels, cases)
    output_dir = Path(output_dir or base / "test")
    for destination in (output_dir / "raw", output_dir / "postprocessed"):
        if destination.resolve() == input_dir.resolve() or (
            labels and destination.resolve() == labels.resolve()
        ):
            raise ValueError(
                "Mask output directories must differ from the input and label directories."
            )
    raw, final = _directories(output_dir, cases)
    if not labels and (final / "summary.json").exists():
        raise FileExistsError(
            "This directory contains a scored test run. Choose a new --output folder."
        )
    for index, case in enumerate(cases, 1):
        print(f"Predicting {case} ({index}/{len(cases)})")
        volume, _, props = processor.preprocess_test_case(images[case], stage["current_spacing"])
        _export(
            trainer.network, config, device, mirror, plans, volume, props, raw / f"{case}.nii.gz"
        )
    apply_postprocessing(raw, final, cases, rules)
    if labels:
        evaluate(final, labels, cases, config, label_ids(config, plans))
    print(f"Test masks saved in {final}.")
