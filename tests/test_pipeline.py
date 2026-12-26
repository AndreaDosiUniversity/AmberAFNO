"""CPU checks for paper settings, correct masks, checkpointing and the command line."""

import hashlib
import json
import os
import pickle
import shutil
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
import torch

from tests.synthetic import write_dataset
from unetr_pp import configuration as cfg
from unetr_pp.__main__ import main
from unetr_pp.inference.metrics import hd95, regions
from unetr_pp.inference.pipeline import predict_test
from unetr_pp.inference.sliding_window import predict_volume, window_starts
from unetr_pp.postprocessing.connected_components import (
    determine_postprocessing,
    filter_components,
)
from unetr_pp.preprocessing.cropping import check_geometry
from unetr_pp.preprocessing.planning import (
    SYNAPSE_IDS,
    image_files,
    label_ids,
    output_ids,
    preprocessor,
    read_plan,
)
from unetr_pp.run import run_training
from unetr_pp.run.default_configuration import get_default_configuration, trainer_for
from unetr_pp.training.checkpoints import read_checkpoint, restore_weights
from unetr_pp.training.loss import dice_ce, segmentation_loss


def setUpModule():
    torch.set_num_threads(min(2, torch.get_num_threads()))


def run_original(paths, *flags):
    config = paths.experiment
    args = ["run_training.py", "3d_fullres", config.trainer, str(config.task_id), "0", *flags]
    env = {"DATASET_PATH": str(paths.data), "RESULTS_FOLDER": str(paths.results)}
    with (
        patch.object(sys, "argv", args),
        patch.dict(os.environ, env, clear=True),
        patch("torch.cuda.is_available", return_value=False),
    ):
        run_training.main()


class PaperTests(unittest.TestCase):
    def test_splits_and_presets(self):
        self.assertEqual(
            (cfg.EPOCHS, cfg.INITIAL_LR, cfg.WEIGHT_DECAY, cfg.OVERLAP), (1000, 0.01, 3e-5, 0.5)
        )
        for key, counts, shape, channels, classes, ds in [
            ("acdc", (160, 40), (16, 160, 160), 1, 4, True),
            ("synapse", (18, 12), (64, 128, 128), 1, 9, True),
            ("brats", (387, 73), (128, 128, 128), 4, 4, False),
        ]:
            c = cfg.EXPERIMENTS[key]
            split = cfg.read_split(c)
            self.assertEqual((len(split["train"]), len(split["val"])), counts)
            self.assertFalse(set(split["train"]) & set(split["val"]))
            self.assertEqual(
                (c.patch, c.channels, c.classes, c.deep_supervision), (shape, channels, classes, ds)
            )
            if key == "acdc":
                self.assertEqual(c.batch_size, 4)
                train = {case.split("_")[0] for case in split["train"]}
                val = {case.split("_")[0] for case in split["val"]}
                self.assertFalse(train & val)

    def test_released_files_unchanged(self):
        # Digests from the original distribution, independent of the model type tests.
        expected = {
            "unetr_pp/network_architecture/acdc/amber_afno_ds.py": "fe2eff4e34e6ecd60e85ad81d6070bdf1e355cc7bab6d66ef8f0e1cc0c5c7e10",
            "unetr_pp/network_architecture/synapse/amber_afno_ds.py": "e1024d9a40e8e4afebbb4232e4a421d7d2b0e960d4ed75fb9d1c469803e21736",
            "unetr_pp/network_architecture/tumor/amber_afno.py": "2142dc338ae74c6d888b9c11e7c5cb6bb01464c5b6e13b8698f9b5dbb83755b7",
            "unetr_pp/run/run_training.py": "10172d51391847933d0ef9e2847e7e07b8df4f1c8bfe1de1cf16084dcee32403",
            "training_scripts/run_training_acdc_afno_ds.sh": "da6d82f316f8b9aa78af3bdf090a01ef9b5994ccc086c8bcd956f40d6b850d9d",
            "training_scripts/run_training_synapse_afno_ds.sh": "89670d9a7771a0bd418d93bbfdd77b6817933862a0fac87f7226b6abd3775d76",
            "training_scripts/run_training_tumor_afno.sh": "ba93ab503c26fc617251ccaab391ded1a0b4ea7229c5f0b10657aee1fb47700b",
        }
        root = Path(__file__).resolve().parents[1]
        for path, digest in expected.items():
            self.assertEqual(hashlib.sha256((root / path).read_bytes()).hexdigest(), digest, path)

    def test_wrong_trainer(self):
        with self.assertRaisesRegex(ValueError, "amber_trainer_acdc_afno_ds"):
            get_default_configuration(
                "3d_fullres", "Task001_ACDC", "amber_trainer_tumor_afno", "unetr_pp_Plansv2.1"
            )

    def test_equation_8(self):
        logits = torch.zeros(1, 2, 1, 1, 2)
        labels = torch.tensor([0.0, 1.0]).reshape(1, 1, 1, 1, 2)
        expected = 1 - 1 / 1.5 + np.log(2)
        self.assertAlmostEqual(dice_ce(logits, labels).item(), expected, places=6)
        outputs = (logits, logits + torch.tensor([0.0, 1.0]).view(1, 2, 1, 1, 1), logits)
        weighted = (5 * dice_ce(logits, labels) + 2 * dice_ce(outputs[1], labels)) / 7
        torch.testing.assert_close(segmentation_loss(outputs, labels), weighted)

    def test_original_checkpoint_shapes(self):
        # Ordered state_dict keys and shapes from the uploaded trainers' active constructors.
        for key, classes, module, digest in [
            (
                "acdc",
                4,
                "acdc.amber_afno_ds",
                "334506586b202229b24dc48e5d20cc595e88330c0319538c35702b7cc4a48992",
            ),
            (
                "synapse",
                14,
                "synapse.amber_afno_ds",
                "869cb602b2ea0c7b8c0cf8e0d4c62dd5b40698e9753b75b3db19a30bb6cad5d8",
            ),
            (
                "synapse",
                9,
                "synapse.amber_afno_ds",
                "c22a3cd090fe290c6be95cf1511d27dc1402ca4bca8f874d52a3a0d378270447",
            ),
            (
                "brats",
                4,
                "tumor.amber_afno",
                "1c38a2a56785fb76fad82cfb6fe64239cc17981537da10b260d1f87fe086ded1",
            ),
        ]:
            with self.subTest(dataset=key, classes=classes), TemporaryDirectory() as tmp:
                c = cfg.EXPERIMENTS[key]
                plans = Path(tmp) / cfg.PLAN_NAME
                plans.write_bytes(
                    pickle.dumps(
                        {
                            "num_modalities": c.channels,
                            "num_classes": classes - 1,
                            "plans_per_stage": {0: {}},
                            "data_identifier": "original",
                        }
                    )
                )
                trainer = trainer_for(c)(str(plans), 0, output_folder=tmp, dataset_directory=tmp)
                trainer.initialize_network()
                model = trainer.network
                self.assertEqual(type(model).__module__, f"unetr_pp.network_architecture.{module}")
                self.assertEqual(getattr(model, "do_ds", False), c.deep_supervision)
                state = model.state_dict()
                layout = json.dumps([(k, list(v.shape)) for k, v in state.items()]).encode()
                self.assertEqual(hashlib.sha256(layout).hexdigest(), digest)
                # The only tolerated difference is the original DataParallel prefix.
                restore_weights(model, {"state_dict": {"module." + k: v for k, v in state.items()}})
                with self.assertRaisesRegex(ValueError, "Incompatible checkpoint"):
                    restore_weights(model, {"state_dict": dict(list(state.items())[1:])})
                # Meta tensors exercise full patch sizes without allocating activation maps.
                model = model.to("meta").eval()
                inputs = torch.empty((1, c.channels, *c.patch), device="meta")
                with torch.inference_mode():
                    outputs = model(inputs)
                if c.deep_supervision:
                    self.assertIsInstance(outputs, list)
                    self.assertEqual(len(outputs), 3)
                    outputs = outputs[0]
                self.assertEqual(outputs.shape, (1, classes, *c.patch))

    def test_region_ids_and_spacing(self):
        self.assertEqual(
            regions(cfg.EXPERIMENTS["brats"], (0, 1, 2, 3)),
            {"WT": (1, 2, 3), "ET": (3,), "TC": (2, 3)},
        )
        self.assertEqual(regions(cfg.EXPERIMENTS["synapse"], SYNAPSE_IDS)["pancreas"], (11,))
        a, b = np.zeros((5, 5, 5), bool), np.zeros((5, 5, 5), bool)
        a[1, 2, 3] = b[3, 2, 3] = True
        self.assertEqual(hd95(a, b, (2.5, 1, 1)), 5.0)
        self.assertIsNone(hd95(a, np.zeros_like(b), (1, 1, 1)))

    def test_window_coverage_and_mirroring(self):
        self.assertEqual(list(window_starts(16, 8)), [0, 4, 8])
        c = replace(cfg.EXPERIMENTS["acdc"], patch=(8, 8, 8))
        model = torch.nn.Conv3d(c.channels, c.classes, 1)
        image = np.random.default_rng(42).standard_normal((1, 5, 9, 17)).astype(np.float32)
        with torch.no_grad():
            expected = model(torch.from_numpy(image)[None]).softmax(1)[0].numpy()
        actual = predict_volume(model, image, c, torch.device("cpu"), mirror=True)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

    def test_components(self):
        mask = np.zeros((4, 4, 4), np.uint8)
        mask[0, 0, 0] = mask[3, 3, 3] = 1
        np.testing.assert_array_equal(filter_components(mask, [1]), mask)
        mask[3, 3, 2] = 2
        expected = mask.copy()
        expected[0, 0, 0] = 0
        np.testing.assert_array_equal(filter_components(mask, [[1, 2]]), expected)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, array in (("raw", mask), ("labels", expected)):
                (root / name).mkdir()
                sitk.WriteImage(sitk.GetImageFromArray(array), str(root / name / "case.nii.gz"))
            rules = determine_postprocessing(root / "raw", root / "labels", ["case"], (1, 2))
            self.assertEqual(rules, [[1, 2]])

    def test_incomplete_channels_and_leakage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "case_0000.nii.gz").touch()
            with self.assertRaises(ValueError):
                image_files(root, 4)
            split = root / "split.json"
            split.write_text(json.dumps({"train": ["a"], "val": ["a"]}))
            with self.assertRaises(ValueError):
                cfg.read_split(cfg.EXPERIMENTS["acdc"], split)


class PipelineTests(unittest.TestCase):
    def test_three_cli_workflows(self):
        # Use the full encoders, but shrink the patch and epoch for CPU regression tests.
        for key, preset in cfg.EXPERIMENTS.items():
            config = replace(preset, patch=(8, 16, 16))
            with (
                self.subTest(dataset=key),
                TemporaryDirectory() as tmp,
                patch.dict(cfg.EXPERIMENTS, {key: config}),
                patch.multiple(cfg, EPOCHS=1, TRAIN_BATCHES=1, VALIDATION_BATCHES=1),
            ):
                root = Path(tmp)
                p = cfg.Paths(root / "data", root / "results", config)
                split = write_dataset(p)
                common = [key, "--data", str(p.data)]
                args = [*common, "--results", str(p.results), "--device", "cpu"]
                main(["preprocess", *common, "--split", str(split), "--workers", "2"])
                plans, stage, folder = read_plan(p)
                self.assertEqual(tuple(stage["patch_size"]), config.patch)
                self.assertEqual(stage["batch_size"], config.batch_size)
                if key == "synapse":
                    self.assertEqual(label_ids(config, plans), SYNAPSE_IDS)
                self.assertTrue((folder / "val.npz").is_file())
                run_original(p, *(["--use_compressed_data"] if key == "synapse" else []))
                self.assertTrue((p.run / "model_final_checkpoint.model").is_file())
                state = read_checkpoint(p.run / "model_best.model")
                self.assertIn("optimizer_state_dict", state)
                metadata = pickle.loads((p.run / "model_best.model.pkl").read_bytes())
                self.assertEqual(metadata["name"], config.trainer)
                self.assertEqual(metadata["plans"]["num_classes"], plans["num_classes"])
                self.assertTrue((p.run.parent / "plans.pkl").exists())
                self.assertEqual(state["epoch"], 1)
                self.assertEqual(state["split"]["val"], ["val"])
                del state
                with self.assertRaises(FileNotFoundError):
                    predict_test(p, torch.device("cpu"))
                run_original(p, "-val", "--valbest")
                pp = p.run / "best" / "postprocessing.json"
                before = pp.read_bytes()
                self.assertEqual(json.loads(before)["epoch"], 1)
                self.assertTrue((p.run / "best/validation/postprocessed/summary.json").exists())
                main(["test", *args])
                final = p.run / "best/test/postprocessed"
                self.assertFalse((final / "summary.json").exists())
                pred = sitk.ReadImage(str(final / "test.nii.gz"))
                truth = sitk.ReadImage(str(p.raw / "labelsTs/test.nii.gz"))
                check_geometry(truth, pred, "test")
                self.assertTrue(
                    set(np.unique(sitk.GetArrayFromImage(pred))) <= set(output_ids(config, plans))
                )
                main(["test", *args, "--labels", str(p.raw / "labelsTs")])
                summary = json.loads((final / "summary.json").read_text())
                self.assertEqual(list(summary["cases"]), ["test"])
                self.assertTrue(0 <= summary["mean"]["dice"] <= 1)
                self.assertEqual(pp.read_bytes(), before)
                pp.write_text(json.dumps({**json.loads(before), "epoch": 0}))
                with self.assertRaisesRegex(ValueError, "changed"):
                    predict_test(p, torch.device("cpu"))

                if key == "acdc":
                    # Simulate receiving only a legacy checkpoint pair and its validation filters.
                    external = root / "detached" / "fold_0"
                    external.mkdir(parents=True)
                    shutil.copy(p.run / "model_best.model.pkl", external)
                    legacy = read_checkpoint(p.run / "model_best.model")
                    legacy.pop("split")
                    legacy["plot_stuff"] = (
                        [np.float32(0.5)],
                        [np.float32(0.5)],
                        [],
                        [np.float64(0.4)],
                    )
                    torch.save(legacy, external / "model_best.model")
                    del legacy
                    original_rules = external / "postprocessing.json"
                    original_rules.write_text(
                        json.dumps(
                            {
                                "for_which_classes": json.loads(before)["for_which_classes"],
                                "min_valid_object_sizes": "None",
                            }
                        )
                    )
                    main(
                        [
                            "test",
                            key,
                            "--model-dir",
                            str(external),
                            "--input",
                            str(p.raw / "imagesTs"),
                            "--postprocessing",
                            str(original_rules),
                            "--device",
                            "cpu",
                        ]
                    )
                    restored = sitk.ReadImage(str(external / "best/test/postprocessed/test.nii.gz"))
                    np.testing.assert_array_equal(
                        sitk.GetArrayFromImage(pred), sitk.GetArrayFromImage(restored)
                    )

    def test_multistage_archive(self):
        with TemporaryDirectory() as temp:
            config = cfg.EXPERIMENTS["synapse"]
            paths = cfg.Paths(Path(temp) / "data", Path(temp) / "results", config)
            paths.prepared.mkdir(parents=True)
            plan_path = paths.prepared / cfg.PLAN_NAME
            source = {
                "num_modalities": 1,
                "num_classes": 13,
                "data_identifier": "original",
                "plans_per_stage": {
                    0: {"batch_size": 8},
                    1: {"batch_size": 1, "patch_size": [16, 32, 32]},
                },
            }
            original = pickle.dumps(source)
            plan_path.write_bytes(original)
            plans, stage, folder = read_plan(paths)
            self.assertEqual(folder.name, "original_stage1")
            self.assertEqual(plans["plans_per_stage"][0]["batch_size"], 8)
            self.assertEqual(tuple(stage["patch_size"]), config.patch)
            self.assertEqual(stage["batch_size"], config.batch_size)
            self.assertEqual(plan_path.read_bytes(), original)

    def test_resume_and_final_checkpoint(self):
        # Extend a short run to verify restoration of both optimizer and epoch counters.
        config = replace(
            cfg.EXPERIMENTS["acdc"],
            patch=(8, 16, 16),
        )
        with (
            TemporaryDirectory() as tmp,
            patch.dict(cfg.EXPERIMENTS, {"acdc": config}),
            patch.multiple(cfg, EPOCHS=1, TRAIN_BATCHES=1, VALIDATION_BATCHES=1),
        ):
            root = Path(tmp)
            p = cfg.Paths(root / "data", root / "results", config)
            split = write_dataset(p)
            base = ["acdc", "--data", str(p.data)]
            main(["preprocess", *base, "--split", str(split)])
            args = [*base, "--results", str(p.results), "--device", "cpu"]
            run_original(p)
            with patch.object(cfg, "EPOCHS", 2):
                run_original(p, "-c")
            history = [
                json.loads(line) for line in (p.run / "history.jsonl").read_text().splitlines()
            ]
            self.assertEqual([entry["epoch"] for entry in history], [1, 2])
            self.assertAlmostEqual(history[1]["lr"], cfg.INITIAL_LR * 0.5**0.9)
            args.extend(["--checkpoint", "final"])
            main(["validate", *args])
            main(["test", *args])
            metadata = json.loads((p.run / "final/postprocessing.json").read_text())
            self.assertEqual(metadata["epoch"], 2)
            self.assertTrue(metadata["mirror"])
            self.assertTrue((p.run / "final/test/postprocessed/test.nii.gz").exists())

    def test_unsplit_brats(self):
        with TemporaryDirectory() as tmp:
            config = cfg.EXPERIMENTS["brats"]
            root = Path(tmp)
            p = cfg.Paths(root / "data", root / "results", config)
            split = write_dataset(p)
            main(["preprocess", "brats", "--data", str(p.data), "--split", str(split)])
            plans, stage, _ = read_plan(p)
            original = image_files(p.raw / "imagesTs", 4)["test"]
            combined = sitk.JoinSeries([sitk.ReadImage(f) for f in original])
            sitk.WriteImage(combined, str(root / "test.nii.gz"))
            files = image_files(root, 4)["test"]
            processor = preprocessor(plans)
            expected = processor.preprocess_test_case(original, stage["current_spacing"])[0]
            actual = processor.preprocess_test_case(files, stage["current_spacing"])[0]
            np.testing.assert_allclose(expected, actual, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
