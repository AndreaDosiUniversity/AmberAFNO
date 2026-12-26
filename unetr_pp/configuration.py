"""AMBER-AFNO experiment presets. Spatial tuples are always (D, H, W)."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

from unetr_pp.paths import default_plans_identifier

EPOCHS = 1000
INITIAL_LR = 0.01
WEIGHT_DECAY = 3e-5
OVERLAP = 0.5
TRAIN_BATCHES = 250
VALIDATION_BATCHES = 50
PLAN_NAME = f"{default_plans_identifier}_plans_3D.pkl"
DATA_IDENTIFIER = "unetr_pp_Data_plans_v2.1"
RESAMPLING_SEPARATE_Z_ANISO_THRESHOLD = 3


@dataclass(frozen=True)
class Experiment:
    name: str
    folder: str
    task: str
    patch: tuple[int, int, int]
    channels: int
    classes: int
    batch_size: int
    deep_supervision: bool
    trainer: str

    @property
    def task_id(self):
        return int(self.task[4:7])


EXPERIMENTS = {
    "acdc": Experiment(
        "acdc",
        "DATASET_Acdc",
        "Task001_ACDC",
        (16, 160, 160),
        channels=1,
        classes=4,
        batch_size=4,
        deep_supervision=True,
        trainer="amber_trainer_acdc_afno_ds",
    ),
    "synapse": Experiment(
        "synapse",
        "DATASET_Synapse",
        "Task002_Synapse",
        (64, 128, 128),
        channels=1,
        classes=9,
        batch_size=2,
        deep_supervision=True,
        trainer="amber_trainer_synapse_afno_ds",
    ),
    "brats": Experiment(
        "brats",
        "DATASET_Tumor",
        "Task003_tumor",
        (128, 128, 128),
        channels=4,
        classes=4,
        batch_size=1,
        deep_supervision=False,
        trainer="amber_trainer_tumor_afno",
    ),
}


def read_split(experiment, path=None):
    """Use the original fold-0 IDs unless an explicit alternative is supplied."""
    path = path or Path(__file__).with_name("splits") / f"{experiment.name}.json"
    split = json.loads(Path(path).read_text())
    for key in ("train", "val"):
        cases = split.get(key)
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"{path} requires a nonempty '{key}' list.")
        if any(
            not isinstance(case, str) or not case or Path(case).name != case or case in {".", ".."}
            for case in cases
        ):
            raise ValueError(f"Invalid case ID in {path}.")
        if len(set(cases)) != len(cases):
            raise ValueError(f"Duplicate case IDs in '{key}'.")
    if set(split["train"]) & set(split["val"]):
        raise ValueError("Training and validation cases must be disjoint.")
    return {key: split[key] for key in ("train", "val")}


@dataclass(frozen=True)
class Paths:
    data: Path
    results: Path
    experiment: Experiment
    model_dir: Path | None = None
    prepared_dir: Path | None = None

    @classmethod
    def for_experiment(cls, experiment, data=None, results=None, model_dir=None):
        """Honor the original shell variables and allow per-command overrides."""
        prepared = os.environ.get("unetr_pp_preprocessed") if data is None else None
        if data is None:
            data = Path(os.environ.get("DATASET_PATH", experiment.folder))
            if raw := os.environ.get("unetr_pp_raw_data_base"):
                data = Path(raw).parent
        results = results or Path(os.environ.get("RESULTS_FOLDER", "results"))
        return cls(
            data,
            results,
            experiment,
            model_dir,
            Path(prepared) / experiment.task if prepared else None,
        )

    @property
    def raw(self):
        return self.data / "unetr_pp_raw" / "unetr_pp_raw_data" / self.experiment.task

    def source(self, subdirectory):
        # Original Decathlon-style and split-channel task folders can coexist.
        if (self.raw / subdirectory).is_dir() or not (self.prepared.parent / subdirectory).is_dir():
            return self.raw
        return self.prepared.parent

    @property
    def prepared(self):
        if self.prepared_dir is not None:
            return self.prepared_dir
        # The UNETR++ archives put Task001_ACDC inside Task01_ACDC, etc.
        parent = self.experiment.task.replace("Task00", "Task0", 1)
        return self.raw.parent / parent / self.experiment.task

    @property
    def run(self):
        if self.model_dir is not None:
            return self.model_dir
        name = f"{self.experiment.trainer}__{default_plans_identifier}"
        return self.results / "unetr_pp" / "3d_fullres" / self.experiment.task / name / "fold_0"

    @property
    def plans_file(self):
        # Original training runs store these next to fold_0.
        saved = self.run.parent / "plans.pkl"
        return saved if saved.is_file() else self.prepared / PLAN_NAME

    def split(self):
        for folder in (self.run, self.prepared):
            source = folder / "split.json"
            if source.is_file():
                return read_split(self.experiment, source)
        return read_split(self.experiment)
