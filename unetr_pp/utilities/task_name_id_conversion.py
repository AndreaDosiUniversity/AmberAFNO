"""Task IDs used by the released training scripts."""

from unetr_pp.configuration import EXPERIMENTS


def convert_id_to_task_name(task_id):
    for config in EXPERIMENTS.values():
        if config.task_id == task_id:
            return config.task
    raise ValueError(f"No AMBER-AFNO preset for task {task_id}. Choose 1, 2 or 3.")
