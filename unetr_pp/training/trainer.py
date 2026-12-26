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

"""Training routines shared by the released dataset-specific AMBER-AFNO trainers."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from unetr_pp import configuration as cfg
from unetr_pp.network_architecture.initialization import InitWeights_He
from unetr_pp.preprocessing.planning import label_ids, output_ids, read_plan, save_pickle
from unetr_pp.run.default_configuration import trainer_for
from unetr_pp.training.checkpoints import (
    CHECKPOINTS,
    read_checkpoint,
    restore_weights,
    save_checkpoint,
)
from unetr_pp.training.data import make_generator, prepare_cases
from unetr_pp.training.learning_rate.poly_lr import poly_lr
from unetr_pp.training.loss import segmentation_loss


def _moving_average(values, alpha):
    average = None
    for value in values:
        average = float(value) if average is None else alpha * average + (1 - alpha) * float(value)
    return average


def _next_batch(generator, device):
    batch = next(generator)
    return tuple(
        torch.from_numpy(np.ascontiguousarray(batch[key])).to(device) for key in ("data", "seg")
    )


def load_trainer(paths, checkpoint, device):
    """Instantiate through the same dataset trainer used by run_training.py."""
    plan = paths.run.parent / "plans.pkl"
    if not plan.is_file():
        # A detached .model/.model.pkl pair also contains the original plan.
        sidecar = paths.run / f"{CHECKPOINTS[checkpoint]}.pkl"
        plan = sidecar if sidecar.is_file() else paths.plans_file
    trainer = trainer_for(paths.experiment)(
        str(plan),
        0,
        output_folder=str(paths.run.parent),
        dataset_directory=str(paths.prepared),
        deterministic=False,
    )
    trainer.paths = paths
    trainer.split = paths.split()
    trainer.device = device
    trainer.initialize(training=False)
    trainer.load_checkpoint(checkpoint, train=False)
    return trainer


class Trainer:
    """Fixed fold-0 training with the original trainer and checkpoint interfaces."""

    def __init__(
        self,
        plans_file,
        fold,
        output_folder,
        dataset_directory,
        batch_dice,
        stage,
        unpack_data,
        deterministic,
        fp16,
    ):
        if fold != 0:
            raise ValueError("The published split is fold 0.")
        if fp16:
            raise ValueError("Use the original FP32 launch configuration.")
        self.config = next(c for c in cfg.EXPERIMENTS.values() if c.trainer == type(self).__name__)
        defaults = cfg.Paths.for_experiment(self.config)
        run = Path(output_folder) / "fold_0" if output_folder else defaults.run
        prepared = Path(dataset_directory) if dataset_directory else defaults.prepared
        self.paths = cfg.Paths(defaults.data, defaults.results, self.config, run, prepared)
        self.plans, self.stage_plan, self.folder = read_plan(self.paths, Path(plans_file))
        self.stage = max(self.plans["plans_per_stage"])
        if stage is not None and stage != self.stage:
            raise ValueError("Use the full-resolution stage for AMBER-AFNO.")
        self.init_args = (
            str(plans_file),
            fold,
            str(run.parent),
            str(prepared),
            batch_dice,
            self.stage,
            unpack_data,
            deterministic,
            fp16,
        )
        self.unpack_data = unpack_data
        self.deterministic = deterministic
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_num_epochs = cfg.EPOCHS
        self.initial_lr = cfg.INITIAL_LR
        self.weight_decay = cfg.WEIGHT_DECAY
        self.save_best_checkpoint = self.save_final_checkpoint = True
        self.checkpoint = None
        self.epoch = 0
        self.score = self.best_score = self.train_loss_ma = None
        self.best_train_epoch = self.best_train_loss = None
        self.all_tr_losses, self.all_val_losses = [], []
        self.all_val_losses_tr_mode, self.all_val_eval_metrics = [], []
        self.split = self.paths.split()

    def initialize(self, training=True):
        if self.deep_supervision != self.config.deep_supervision:
            raise ValueError(f"Unexpected deep supervision for {self.config.task}.")
        if training:
            torch.manual_seed(42)
            random.seed(42)
            np.random.seed(42)
            torch.backends.cudnn.deterministic = self.deterministic
            torch.backends.cudnn.benchmark = not self.deterministic
        self.initialize_network()
        self.network.to(self.device)
        if training:
            self.initialize_optimizer_and_scheduler()
        else:
            self.network.eval()
            if self.deep_supervision:
                self.network.do_ds = False

    def load_checkpoint(self, name, train):
        state = read_checkpoint(self.paths.run / CHECKPOINTS[name])
        restore_weights(self.network, state)
        self.checkpoint = name
        self.epoch = int(state.get("epoch", 0))
        if "split" in state and state["split"] != self.split:
            raise ValueError("The checkpoint and prepared split differ. Use the original split.")
        if not train:
            return
        if state.get("optimizer_state_dict") is None:
            raise ValueError("This checkpoint has no optimizer state for resuming training.")
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        (
            self.all_tr_losses,
            self.all_val_losses,
            self.all_val_losses_tr_mode,
            self.all_val_eval_metrics,
        ) = state["plot_stuff"]
        # Old UNETR++ checkpoints sometimes counted one extra completed epoch.
        if self.epoch == len(self.all_tr_losses) + 1:
            self.epoch -= 1
        self.best_train_epoch, self.best_train_loss, self.best_score = state.get(
            "best_stuff", (None, None, None)
        )
        self.score = state.get(
            "val_eval_criterion_MA", _moving_average(self.all_val_eval_metrics, 0.9)
        )
        self.train_loss_ma = state.get("train_loss_MA", _moving_average(self.all_tr_losses, 0.93))

    def load_best_checkpoint(self, train=True):
        self.load_checkpoint("best", train)

    def load_final_checkpoint(self, train=False):
        self.load_checkpoint("final", train)

    def load_latest_checkpoint(self):
        for name in ("final", "latest", "best"):
            if (self.paths.run / CHECKPOINTS[name]).exists():
                self.load_checkpoint(name, train=True)
                return
        raise FileNotFoundError(f"No checkpoint to resume in {self.paths.run}.")

    def _train_epoch(self, generator):
        self.network.train()
        total = 0.0
        for _ in range(cfg.TRAIN_BATCHES):
            images, target = _next_batch(generator, self.device)
            self.optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(self.network(images), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12.0, error_if_nonfinite=True)
            self.optimizer.step()
            total += loss.item()
        return total / cfg.TRAIN_BATCHES

    @torch.inference_mode()
    def _online_validation(self, generator):
        """Use the main head for foreground Dice, including only the eight scored Synapse organs."""
        self.network.eval()
        counts = torch.zeros(
            (self.num_classes, self.num_classes), device=self.device, dtype=torch.long
        )
        loss = 0.0
        for _ in range(cfg.VALIDATION_BATCHES):
            images, target = _next_batch(generator, self.device)
            outputs = self.network(images)
            loss += segmentation_loss(outputs, target).item()
            main = outputs[0] if self.deep_supervision else outputs
            pairs = (target[:, 0].long() * self.num_classes + main.argmax(1)).flatten()
            counts += torch.bincount(pairs, minlength=self.num_classes**2).view_as(counts)
        ids = output_ids(self.config, self.plans)
        selected = [ids.index(k) for k in label_ids(self.config, self.plans)[1:]]
        denominator = (counts.sum(0) + counts.sum(1))[selected]
        valid = denominator > 0
        dice = (
            (2 * counts.diagonal()[selected][valid] / denominator[valid]).mean().item()
            if valid.any()
            else 0.0
        )
        return loss / cfg.VALIDATION_BATCHES, dice

    def _finish_epoch(self, loss, val_loss, dice, lr):
        self.epoch += 1
        self.all_tr_losses.append(loss)
        self.all_val_losses.append(val_loss)
        self.all_val_eval_metrics.append(dice)
        self.score = dice if self.score is None else 0.9 * self.score + 0.1 * dice
        self.train_loss_ma = (
            loss if self.train_loss_ma is None else 0.93 * self.train_loss_ma + 0.07 * loss
        )
        if self.best_train_loss is None or self.train_loss_ma + 5e-4 < self.best_train_loss:
            self.best_train_loss, self.best_train_epoch = self.train_loss_ma, self.epoch - 1
        improved = self.best_score is None or self.score > self.best_score
        if improved:
            self.best_score = self.score
        print(
            f"Epoch {self.epoch}/{self.max_num_epochs}  lr {lr:.6f}  loss {loss:.5f}  "
            f"validation Dice {dice:.5f}  moving average {self.score:.5f}",
            flush=True,
        )
        record = {
            "epoch": self.epoch,
            "lr": lr,
            "loss": loss,
            "val_loss": val_loss,
            "dice": dice,
            "score": self.score,
        }
        with (self.paths.run / "history.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        if improved and self.save_best_checkpoint:
            save_checkpoint(self, "best")
        # Preserve the released trainers' recovery step at zero-based epoch 100.
        if self.epoch == 101 and dice == 0:
            self.optimizer.param_groups[0]["momentum"] = 0.95
            self.network.apply(InitWeights_He(1e-2))
        if self.epoch == self.max_num_epochs and self.save_final_checkpoint:
            save_checkpoint(self, "final")
        else:
            save_checkpoint(self, "latest")

    def run_training(self):
        run = self.paths.run
        if self.checkpoint is None and any((run / f).exists() for f in CHECKPOINTS.values()):
            raise FileExistsError(
                f"Checkpoints already exist in {run}. Use -c or change RESULTS_FOLDER."
            )
        if self.epoch >= self.max_num_epochs:
            print("Training is already complete.")
            return
        prepared_split = self.paths.prepared / "split.json"
        if prepared_split.is_file() and cfg.read_split(self.config, prepared_split) != self.split:
            raise ValueError("Split differs from preprocessing. Choose a separate data root.")
        workers = int(os.environ.get("AMBER_WORKERS", "0"))
        if workers < 0:
            raise ValueError("AMBER_WORKERS must be nonnegative.")
        prepare_cases(self.folder, self.split, compressed=not self.unpack_data)
        run.mkdir(parents=True, exist_ok=True)
        save_pickle(self.plans, run.parent / "plans.pkl")
        (run / "split.json").write_text(json.dumps(self.split, indent=2) + "\n")
        print(
            f"{type(self).__name__} on {self.device}  patch {self.config.patch}  "
            f"batch size {self.config.batch_size}  deep supervision {self.deep_supervision}"
        )
        train_gen, val_gen = [
            make_generator(
                self.config,
                self.plans,
                self.stage_plan,
                self.folder,
                self.split[key],
                key == "train",
                workers,
            )
            for key in ("train", "val")
        ]
        try:
            while self.epoch < self.max_num_epochs:
                lr = poly_lr(self.epoch, self.max_num_epochs, self.initial_lr, 0.9)
                self.optimizer.param_groups[0]["lr"] = lr
                loss = self._train_epoch(train_gen)
                val_loss, dice = self._online_validation(val_gen)
                self._finish_epoch(loss, val_loss, dice, lr)
        finally:
            if workers:
                for generator in (train_gen, val_gen):
                    generator._finish()
        self.checkpoint = "final" if self.save_final_checkpoint else "latest"

    def validate(
        self,
        save_softmax=False,
        validation_folder_name="validation_raw",
        run_postprocessing_on_folds=True,
        overwrite=True,
        do_mirroring=True,
    ):
        from unetr_pp.inference.pipeline import validate

        if self.deep_supervision:
            self.network.do_ds = False
        return validate(
            self,
            mirror=do_mirroring,
            save_softmax=save_softmax,
            folder_name=validation_folder_name,
            postprocess=run_postprocessing_on_folds,
            overwrite=overwrite,
        )

    def find_lr(self):
        raise ValueError(
            "The AMBER-AFNO experiments use a fixed initial rate of 0.01. Omit --find_lr."
        )
