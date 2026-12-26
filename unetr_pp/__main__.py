"""Portable preprocessing and inference commands for the original AMBER-AFNO trainers."""

import argparse
from pathlib import Path

from unetr_pp.configuration import EXPERIMENTS, Paths


def arguments():
    parser = argparse.ArgumentParser(
        prog="python -m unetr_pp",
        description="AMBER-AFNO preprocessing, validation and inference.",
        epilog="For training use python -m unetr_pp.run.run_training. See the README for trainer names.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("preprocess", "Prepare labeled NIfTI volumes with the UNETR++ 3D pipeline."),
        ("validate", "Predict the labeled fold and determine connected-component postprocessing."),
        ("test", "Predict new volumes and reuse the validated postprocessing rules."),
    ):
        sub = commands.add_parser(name, help=description, description=description)
        sub.add_argument("dataset", choices=EXPERIMENTS)
        sub.add_argument("--data", type=Path, help="Dataset root containing unetr_pp_raw.")
        if name == "preprocess":
            sub.add_argument(
                "--split", type=Path, help="Optional JSON file with train and val case IDs."
            )
            sub.add_argument(
                "--workers", type=int, default=1, help="Parallel preprocessing workers."
            )
            continue
        location = sub.add_mutually_exclusive_group()
        location.add_argument(
            "--results", type=Path, help="Root containing the unetr_pp results tree."
        )
        location.add_argument(
            "--model-dir", type=Path, help="Existing fold_0 folder containing .model files."
        )
        sub.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
        sub.add_argument("--checkpoint", choices=("best", "final"), default="best")
        if name == "validate":
            sub.add_argument(
                "--no-mirror",
                action="store_true",
                help="Disable mirroring for validation and subsequent tests.",
            )
        else:
            sub.add_argument(
                "--postprocessing",
                type=Path,
                help="Existing UNETR++ postprocessing.json for this checkpoint.",
            )
            sub.add_argument("--input", type=Path, help="NIfTI image directory, default imagesTs.")
            sub.add_argument(
                "--output", type=Path, help="Destination for raw and postprocessed subdirectories."
            )
            sub.add_argument(
                "--labels", type=Path, help="Optional ground truth folder for scoring only."
            )
    return parser


def main(argv=None):
    parser = arguments()
    args = parser.parse_args(argv)
    config = EXPERIMENTS[args.dataset]
    try:
        if args.command == "preprocess":
            from unetr_pp.preprocessing.planning import preprocess

            if args.workers < 1:
                parser.error("Preprocessing requires at least one worker.")
            preprocess(Paths.for_experiment(config, args.data), args.split, args.workers)
            return
        import torch

        from unetr_pp.inference.pipeline import predict_test
        from unetr_pp.training.trainer import load_trainer

        paths = Paths.for_experiment(config, args.data, args.results, args.model_dir)
        device_name = args.device
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        if device_name == "cuda" and not torch.cuda.is_available():
            parser.error(
                "CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build."
            )
        device = torch.device(device_name)
        if args.command == "validate":
            trainer = load_trainer(paths, args.checkpoint, device)
            trainer.validate(do_mirroring=not args.no_mirror)
        else:
            predict_test(
                paths,
                device,
                args.checkpoint,
                args.input,
                args.output,
                args.labels,
                args.postprocessing,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
