"""Read and write the original UNETR++ .model and .model.pkl pair."""

import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from unetr_pp.preprocessing.planning import save_pickle

CHECKPOINTS = {
    "best": "model_best.model",
    "final": "model_final_checkpoint.model",
    "latest": "model_latest.model",
}


def fingerprint(path):
    """Tie validation rules to the actual weights, even when a file is replaced."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_checkpoint(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing checkpoint {path}. Check the task, fold and results directory."
        )
    # Older training histories contain np.mean results. Allow only the scalar
    # types needed by those histories in addition to PyTorch's default types.
    scalar_types = [np.core.multiarray.scalar, np.dtype]
    scalar_types += [type(np.dtype(t)) for t in (np.float32, np.float64, np.int32, np.int64)]
    with torch.serialization.safe_globals(scalar_types):
        state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "state_dict" not in state:
        raise ValueError(f"{path} is missing the UNETR++ state_dict.")
    return state


def restore_weights(network, state):
    weights = state["state_dict"]
    if weights and all(key.startswith("module.") for key in weights):
        # Original multi-GPU runs may have used nn.DataParallel.
        torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(weights, "module.")
    try:
        network.load_state_dict(weights, strict=True)
    except RuntimeError as error:
        raise ValueError(
            f"Incompatible checkpoint for {type(network).__module__}. "
            "Check the original trainer and plans, including num_classes. "
            f"{error}"
        ) from error


def save_checkpoint(trainer, name):
    """Keep the original keys, trainer class path, constructor arguments and plan."""
    path = trainer.paths.run / CHECKPOINTS[name]
    weights = trainer.network.state_dict()
    for key, tensor in weights.items():
        weights[key] = tensor.cpu()
    state = {
        "epoch": trainer.epoch,
        "state_dict": weights,
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "lr_scheduler_state_dict": None,
        "plot_stuff": (
            trainer.all_tr_losses,
            trainer.all_val_losses,
            trainer.all_val_losses_tr_mode,
            trainer.all_val_eval_metrics,
        ),
        "best_stuff": (trainer.best_train_epoch, trainer.best_train_loss, trainer.best_score),
        "val_eval_criterion_MA": trainer.score,
        "train_loss_MA": trainer.train_loss_ma,
        "split": trainer.split,
    }
    meta = OrderedDict(
        init=trainer.init_args,
        name=type(trainer).__name__,
        **{"class": str(type(trainer))},
        plans=trainer.plans,
    )
    temporary = path.with_suffix(".model.tmp")
    torch.save(state, temporary)
    temporary.replace(path)
    save_pickle(meta, Path(f"{path}.pkl"))
