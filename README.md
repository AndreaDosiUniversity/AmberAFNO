# AMBER-AFNO

[**Less is more: AMBER-AFNO - a new benchmark for lightweight 3D medical image segmentation**](https://www.sciencedirect.com/science/article/pii/S0957417426014314)  
Andrea Dosi, Semanto Mondal, Rajib Chandra Ghosh, Massimo Brescia and Giuseppe Longo  
*Expert Systems with Applications*, 324, 132518 (2026) · [DOI](https://doi.org/10.1016/j.eswa.2026.132518)

AMBER-AFNO segments 3D medical images with a four-stage encoder and a lightweight MLP decoder. Adaptive Fourier Neural Operators (AFNO) mix features in the frequency domain in place of multi-head self-attention.

**This repository is based on [UNETR++](https://github.com/Amshaker/unetr_plus_plus) and uses the same preprocessing and postprocessing procedures.** The pipeline crops the nonzero image region, resamples volumes, normalizes intensities, pads patches and restores predictions to the original image grid. Validation determines which connected-component filters to apply at inference.

For the comparison in the paper, **[LW-CTrans](https://doi.org/10.1016/j.media.2025.105345) was retrained on ACDC, Synapse and BraTS using the same preprocessing and postprocessing as AMBER-AFNO**. The commands below run AMBER-AFNO. This release contains no LW-CTrans implementation or pretrained weights.

[Installation](#installation) · [Datasets](#datasets) · [Training](#training) · [Validation](#validation-and-postprocessing) · [Test inference](#test-set-inference) · [Settings](#experimental-settings)

## Model selection

| Dataset | Model source | Trainer | Deep supervision |
| --- | --- | --- | --- |
| ACDC | [acdc/amber_afno_ds.py](unetr_pp/network_architecture/acdc/amber_afno_ds.py) | [amber_trainer_acdc_afno_ds](unetr_pp/training/network_training/amber_trainer_acdc_afno_ds.py) | Yes |
| Synapse | [synapse/amber_afno_ds.py](unetr_pp/network_architecture/synapse/amber_afno_ds.py) | [amber_trainer_synapse_afno_ds](unetr_pp/training/network_training/amber_trainer_synapse_afno_ds.py) | Yes |
| BraTS | [tumor/amber_afno.py](unetr_pp/network_architecture/tumor/amber_afno.py) | [amber_trainer_tumor_afno](unetr_pp/training/network_training/amber_trainer_tumor_afno.py) | No |

ACDC and Synapse each have their own `AmberThreeDimAFNODS` implementation. Select the trainer for your dataset even though the class names match. BraTS uses `AmberThreeDimAFNO`. The original code calls this task `tumor`. Validation and inference use the full-resolution output in all three cases.

## Installation

Run the commands from the repository root. The following environment uses Python 3.12. For GPU training, install matching [PyTorch 2.5.1 and torchvision 0.20.1 builds](https://pytorch.org/get-started/previous-versions/#v251) for your CUDA environment before installing the remaining requirements.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unetr_pp.run.run_training --help
python -m unetr_pp --help
```

Training uses CUDA when available. Preprocessing runs on the CPU. The standalone validation and test commands also accept `--device cpu` or `--device cuda`.

## Datasets

The links point to the original UNETR++ preprocessed archives. Extract the selected archive under the repository root, keeping its directory structure. **Skip preprocessing if you already have the prepared data.**

| Preprocessed data | CLI name | Default data root | Task | Train / held out | Modalities |
| --- | --- | --- | --- | ---: | --- |
| [ACDC](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/abdelrahman_youssief_mbzuai_ac_ae/EY9qieTkT3JFrhCJQiwZXdsB1hJ4ebVAtNdBNOs2HAo3CQ?e=VwfFHC) | `acdc` | `DATASET_Acdc` | `Task001_ACDC` | 160 / 40 | Cine MRI |
| [Synapse](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/abdelrahman_youssief_mbzuai_ac_ae/EbHDhSjkQW5Ak9SMPnGCyb8BOID98wdg3uUvQ0eNvTZ8RA?e=YVhfdg) | `synapse` | `DATASET_Synapse` | `Task002_Synapse` | 18 / 12 | Abdominal CT |
| [BraTS](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/abdelrahman_youssief_mbzuai_ac_ae/EaQOxpD2yE5Btl-UEBAbQa0BYFBCL4J2Ph-VF_sqZlBPSQ?e=DFY41h) | `brats` | `DATASET_Tumor` | `Task003_tumor` | 387 / 73 | Four brain MRI channels |

The fixed [case lists](unetr_pp/splits) come from the original fold-0 trainers. The `val` lists identify the labeled held-out cases from the study. Use the validation commands below to score them. The `test` command reads a separate image directory and works without labels. A separate set of test images is only needed for that command.

### Using raw images

For ACDC, the default raw directory is `DATASET_Acdc/unetr_pp_raw/unetr_pp_raw_data/Task001_ACDC/`. Substitute the data root and task from the table for the other datasets. If the data lives elsewhere, run `export DATASET_PATH=/path/to/DATASET_Acdc` before the commands. Change the variable when switching datasets.

| Path inside the raw task | Contents |
| --- | --- |
| `dataset.json` | UNETR++ metadata with numeric string keys in `modality` and `labels`, including background label `0` |
| `imagesTr/` | Images for **both** lists of labeled cases |
| `labelsTr/` | One integer segmentation named `<case>.nii.gz` for every labeled case |
| `imagesTs/` | Optional test images |
| `labelsTs/` | Optional test masks for scoring |

Use filenames such as `patient001_frame01_0000.nii.gz` for an ACDC image and `patient001_frame01.nii.gz` for its mask. Synapse also uses one channel. BraTS uses `_0000` through `_0003` in the order specified by the training metadata. Keep this order for inference. The loader also accepts a single `<case>.nii.gz` file with all modalities along the fourth axis for multimodal data. It can read the original two-digit task folders (`Task01_ACDC`, `Task02_Synapse`, `Task03_tumor`) when the corresponding split-channel folder is absent.

- **ACDC** uses 1 for the right ventricle, 2 for myocardium and 3 for the left ventricle.
- **Synapse** uses the original organ IDs 1, 2, 3, 4, 6, 7, 8 and 11 for spleen, right kidney, left kidney, gallbladder, liver, stomach, aorta and pancreas. The original trainer sets the number of outputs to `plans["num_classes"] + 1`. A plan with 13 foreground classes retains all 14 output channels and scores the eight listed organs. A plan with eight foreground classes uses nine outputs. Keep the label encoding and plan that were used to train the checkpoint.
- **BraTS** uses the UNETR++ encoding with edema 1, non-enhancing or necrotic core 2 and enhancing tumor 3. The evaluated regions are whole tumor (1, 2, 3), enhancing tumor (3) and tumor core (2, 3).

Run the line for your dataset once. The raw-data pipeline estimates spacing and normalization statistics from the training IDs and applies the saved plan to every case.

```bash
python -m unetr_pp preprocess acdc
python -m unetr_pp preprocess synapse
python -m unetr_pp preprocess brats
```

The prepared task directory contains `unetr_pp_Plansv2.1_plans_3D.pkl`, a full-resolution stage folder and `gt_segmentations/`. For example, ACDC uses `DATASET_Acdc/unetr_pp_raw/unetr_pp_raw_data/Task01_ACDC/Task001_ACDC/`. Preprocessing stops if that directory already exists. Only load trusted archives, since UNETR++ plans and case properties use Python pickle.

For a separate experiment with different IDs, pass `--split /path/to/split.json` to preprocessing. Its `train` and `val` arrays must contain disjoint case IDs without suffixes. Training reuses this split. With an existing UNETR++ archive, put `split.json` alongside the task plan. Use a separate results directory for each experiment.

## Training

Choose the command for your dataset. Each command calls the [original Python training script](unetr_pp/run/run_training.py) with the network, trainer, task ID and fold used by its shell launcher.

```bash
# ACDC
python -m unetr_pp.run.run_training 3d_fullres amber_trainer_acdc_afno_ds 1 0

# Synapse
python -m unetr_pp.run.run_training 3d_fullres amber_trainer_synapse_afno_ds 2 0

# BraTS
python -m unetr_pp.run.run_training 3d_fullres amber_trainer_tumor_afno 3 0
```

The original launchers [run_training_acdc_afno_ds.sh](training_scripts/run_training_acdc_afno_ds.sh), [run_training_synapse_afno_ds.sh](training_scripts/run_training_synapse_afno_ds.sh) and [run_training_tumor_afno.sh](training_scripts/run_training_tumor_afno.sh) retain the authors' machine-specific paths. The commands above use the same entry point with local defaults. To use your own directories, set `DATASET_PATH` to the selected dataset root and `RESULTS_FOLDER` to the parent of the results tree before running the commands. Keep those settings for validation and testing.

**The best weights were typically reached around epoch 700 in the original experiments.** The schedule runs for 1,000 epochs. The trainer saves `model_best.model` whenever the moving average of foreground validation Dice improves. Let validation select the best epoch for your run.

ACDC checkpoints use this directory by default.

```text
results/unetr_pp/3d_fullres/Task001_ACDC/amber_trainer_acdc_afno_ds__unetr_pp_Plansv2.1/fold_0/
```

For the other datasets, substitute the task and trainer names from the tables above. The fold directory holds the checkpoints, their `.model.pkl` metadata, `split.json` and `history.jsonl`. The parent directory holds `plans.pkl`.

To resume interrupted training, append `-c` to the corresponding command. This command resumes ACDC training.

```bash
python -m unetr_pp.run.run_training 3d_fullres amber_trainer_acdc_afno_ds 1 0 -c
```

Use `--use_compressed_data` to skip creation of the `.npy` cache. The default augmentation runs in the main process. Set `AMBER_WORKERS=2` for two training workers.

## Validation and postprocessing

Training automatically validates `model_final_checkpoint.model`. To evaluate **the best checkpoint** on the labeled held-out cases, run the matching command with both `-val` and `--valbest`.

```bash
python -m unetr_pp.run.run_training 3d_fullres amber_trainer_acdc_afno_ds 1 0 -val --valbest
python -m unetr_pp.run.run_training 3d_fullres amber_trainer_synapse_afno_ds 2 0 -val --valbest
python -m unetr_pp.run.run_training 3d_fullres amber_trainer_tumor_afno 3 0 -val --valbest
```

Validation predicts the full volumes and checks whether keeping the largest connected component improves Dice. It evaluates the foreground jointly and then each class separately. Under `fold_0/best/`, the directories `validation/raw/` and `validation/postprocessed/` contain NIfTI masks and a `summary.json` with case, region and mean scores. The file `postprocessing.json` records the chosen filters, mirroring setting and checkpoint identity.

## Test-set inference

Run the matching best-checkpoint validation command first. Test inference loads the original model and its preprocessing plan, then applies the saved filters. Test labels are optional and only used for scoring.

```bash
python -m unetr_pp test acdc
python -m unetr_pp test synapse
python -m unetr_pp test brats
```

The default input is `imagesTs/`. The final masks are saved in `fold_0/best/test/postprocessed/` and the unfiltered masks in `fold_0/best/test/raw/`. Each `<case>.nii.gz` uses the original image geometry.

To score a separate Synapse test set, supply the image, output and label directories. Omit `--labels` for unlabeled data.

```bash
python -m unetr_pp test synapse \
  --input /path/to/imagesTs \
  --output results/synapse/external \
  --labels /path/to/labelsTs
```

The example writes `results/synapse/external/postprocessed/summary.json`. Each label must match the case ID and image geometry. To use final weights, run validation with `-val` alone or use the automatic validation at the end of training. Then add `--checkpoint final` to the test command. Final-checkpoint results are stored under `fold_0/final/`.

### Existing checkpoints

For an existing run, point `--model-dir` at the directory containing `model_best.model`. Keep the matching `plans.pkl` in the parent directory or the original `model_best.model.pkl` beside the weights. If neither exists, the prepared dataset must supply the matching plans. Only use trusted weights, plans and metadata. The validation command needs the labeled fold and its preprocessed cases.

```bash
python -m unetr_pp validate acdc --model-dir /path/to/fold_0 --data /path/to/DATASET_Acdc
python -m unetr_pp test acdc --model-dir /path/to/fold_0 --data /path/to/DATASET_Acdc --input /path/to/imagesTs
```

Use the same dataset on both commands. For `model_final_checkpoint.model`, add `--checkpoint final` to both. The standalone validation command accepts `--no-mirror` to disable mirroring for validation and subsequent tests. Repeat validation whenever you replace the weights.

If you already have the original UNETR++ component filters for these weights, you can reuse them without the validation set. Supply the matching file explicitly.

```bash
python -m unetr_pp test acdc --model-dir /path/to/fold_0 \
  --input /path/to/imagesTs --postprocessing /path/to/postprocessing.json
```

Legacy files lack a checkpoint fingerprint. Verify that the filters came from the same weights. This option supports the standard largest-component rules with mirroring. For custom size thresholds, run validation to select new filters.

The loader checks every parameter name and shape. It accepts the `module.` prefix added by PyTorch DataParallel. If loading fails, check the dataset, trainer, channel order and original plan before proceeding. Checkpoints created by a different architecture, including the earlier shared implementation, may be incompatible.

## Experimental settings

The [paper](https://doi.org/10.1016/j.eswa.2026.132518) describes the training schedule, datasets, input sizes and use of deep supervision. Spatial dimensions below are ordered as depth, height and width. Output channels include the background.

| Dataset | Patch | Input channels | Output channels | Batch size in this release |
| --- | --- | ---: | ---: | ---: |
| ACDC | 16 × 160 × 160 | 1 | 4 | 4 |
| Synapse | 64 × 128 × 128 | 1 | 14 or 9, from the plan | 2 |
| BraTS | 128 × 128 × 128 | 4 | 4 | 1 |

- Training runs for 1,000 epochs with initial learning rate `0.01` and weight decay `3e-5`. The original trainers use Nesterov SGD, polynomial decay with exponent 0.9 and momentum 0.99 for ACDC and BraTS or 0.95 for Synapse. The Synapse batch size follows the original task configuration of 2. The old base trainer also contained a conflicting override of 1.
- The loss combines Dice and cross-entropy following Equation 8. ACDC and Synapse use relative weights 4/7, 2/7 and 1/7 for the full-resolution and two auxiliary outputs. BraTS uses only the full-resolution prediction.
- Inference uses a single model with 50% sliding-window overlap, Gaussian blending and optional mirroring.
- The evaluation reports Dice on all three datasets and HD95 in millimeters for Synapse and BraTS. HD95 uses the larger of the two directed 95th percentiles in Equation 9. JSON Dice scores use the range 0 to 1. Two empty masks score 1 for Dice. The summary records undefined HD95 values as `null` and excludes them from the mean.

### Architecture and checkpoint compatibility

The three model files, [Python entry point](unetr_pp/run/run_training.py) and [training shell scripts](training_scripts) are unchanged from the release. The active trainers retain their original module paths, class names, model arguments and optimizer settings. They share the data loading, checkpoint and validation code. The [unmodified trainer sources](tests/reference_trainers) serve as references for the compatibility tests.

**The original trainer configurations give different parameter counts from the published tables.** The following comparison keeps the original layer shapes so that existing checkpoints can load. The paper's results below are reference values.

| Dataset | Original encoder widths | Blocks per stage | Trainable parameters in code | Parameters in the paper |
| --- | --- | --- | ---: | ---: |
| ACDC | 32, 64, 128, 256 | 3, 6, 40, 3 | 9.83 M | 14.77 M |
| Synapse | 64, 128, 320, 512 | 3, 3, 3, 3 | 17.58 M with 14 outputs or 17.57 M with 9 | 14.86 M |
| BraTS | 64, 128, 320, 512 | 3, 4, 6, 3 | 20.46 M | 9.84 M |

## Published results

Tables 2, 4 and 6 report these scores for AMBER-AFNO. They are provided as reference values from the paper.

| Dataset | Mean DSC (%) | HD95 (mm) |
| --- | ---: | ---: |
| ACDC | 92.85 | — |
| Synapse | 83.76 | 16.96 |
| BraTS | 82.82 | 6.42 |

## Tests

```bash
python -m unittest discover -v
```

The CPU tests exercise all three workflows on synthetic NIfTI volumes with small patches and short training runs. They also check the published patch dimensions, modality grouping, case splits, checkpoint selection, spatial metadata and postprocessing. They compare the trainer arguments and case lists with the original sources and check every ordered parameter name and shape against the original models. Reproducing the benchmark scores requires the real datasets and full training runs.

## Citation and acknowledgments

```bibtex
@article{dosi2026amberafno,
  title   = {Less is more: {AMBER-AFNO} - a new benchmark for lightweight 3D medical image segmentation},
  author  = {Dosi, Andrea and Mondal, Semanto and Ghosh, Rajib Chandra and Brescia, Massimo and Longo, Giuseppe},
  journal = {Expert Systems with Applications},
  volume  = {324},
  pages   = {132518},
  year    = {2026},
  doi     = {10.1016/j.eswa.2026.132518}
}
```

The pipeline builds on Shaker et al., [UNETR++: Delving Into Efficient and Accurate 3D Medical Image Segmentation](https://doi.org/10.1109/TMI.2024.3398728), and inherits routines from [nnFormer](https://github.com/282857341/nnFormer) and [nnU-Net](https://github.com/MIC-DKFZ/nnUNet). See the [Apache 2.0 license](LICENSE) and the attribution notices in the source files.
