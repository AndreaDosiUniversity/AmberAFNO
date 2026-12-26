"""Resolve the three released 3D experiments without changing any input plans."""

from importlib import import_module

from unetr_pp import configuration as cfg
from unetr_pp.paths import default_plans_identifier
from unetr_pp.preprocessing.planning import read_plan


def trainer_for(config):
    module = import_module(f"unetr_pp.training.network_training.{config.trainer}")
    return getattr(module, config.trainer)


def get_default_configuration(network, task, network_trainer, plans_identifier):
    """Return the tuple consumed by the original UNETR++ launcher."""
    config = next((c for c in cfg.EXPERIMENTS.values() if c.task == task), None)
    if config is None or network != "3d_fullres" or plans_identifier != default_plans_identifier:
        raise ValueError(f"Unsupported experiment {network} / {task} / {plans_identifier}.")
    if network_trainer != config.trainer:
        raise ValueError(f"{task} uses {config.trainer}, received {network_trainer}.")

    paths = cfg.Paths.for_experiment(config)
    plans, _, _ = read_plan(paths, paths.plans_file)
    stages = plans["plans_per_stage"]
    return (
        str(paths.plans_file),
        str(paths.run.parent),
        str(paths.prepared),
        len(stages) > 1,
        max(stages),
        trainer_for(config),
    )
