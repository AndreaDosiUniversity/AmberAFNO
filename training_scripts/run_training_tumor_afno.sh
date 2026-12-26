#!/bin/sh

DATASET_PATH=/ibiscostorage/adosi/DATASET_Tumor

export PYTHONPATH=./
export RESULTS_FOLDER=/ibiscostorage/adosi/output_tumor_1000_epochs_afno_kenel_heavy_arch_kern5_stride2_deconv
export unetr_pp_preprocessed="$DATASET_PATH"/unetr_pp_raw/unetr_pp_raw_data/Task03_tumor
export unetr_pp_raw_data_base="$DATASET_PATH"/unetr_pp_raw

python unetr_pp/run/run_training.py 3d_fullres amber_trainer_tumor_afno 3 0
