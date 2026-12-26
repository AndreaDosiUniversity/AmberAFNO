"""Compare the active trainers with the unmodified training sources in the upload.

Parse the original scripts as source, avoiding their unrelated model and profiling
dependencies. Check the actual constructor expressions, including optional settings
that do not affect a model's state_dict shapes.
"""

import ast
import inspect
import unittest
from pathlib import Path

from unetr_pp.configuration import EXPERIMENTS, read_split
from unetr_pp.run.default_configuration import trainer_for


def assigned(tree, target):
    return next(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == target
    )


class TrainerCompatibilityTests(unittest.TestCase):
    def test_original_definitions(self):
        for config in EXPERIMENTS.values():
            with self.subTest(dataset=config.name):
                original = Path(__file__).parent / "reference_trainers" / f"{config.trainer}.py"
                source = ast.parse(original.read_text())
                cls = trainer_for(config)
                active = ast.parse(inspect.getsource(cls))
                fields = [
                    "self.network",
                    "self.optimizer",
                    "self.input_channels",
                    "self.num_classes",
                    "self.deep_supervision",
                ]
                if config.deep_supervision:
                    fields.append("self.num_heads")
                for target in fields:
                    self.assertEqual(
                        ast.dump(assigned(active, target)),
                        ast.dump(assigned(source, target)),
                        target,
                    )
                # Read only literal case lists embedded in the original do_split method.
                method = next(
                    n
                    for n in ast.walk(source)
                    if isinstance(n, ast.FunctionDef) and n.name == "do_split"
                )
                train, val = [
                    ast.literal_eval(node)
                    for node in ast.walk(method)
                    if isinstance(node, ast.List)
                    and len(node.elts) > 5
                    and all(
                        isinstance(item, ast.Constant) and isinstance(item.value, str)
                        for item in node.elts
                    )
                ]
                self.assertEqual(read_split(config), {"train": train, "val": val})
