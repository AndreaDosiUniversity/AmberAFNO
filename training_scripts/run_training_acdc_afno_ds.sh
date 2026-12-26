#!/bin/sh

DATASET_PATH=/ibiscostorage/adosi/DATASET_Acdc

#embed_dims=[32, 64, 128, 256] depths = [3, 4, 6, 3] group = 32
CHECKPOINT_PATH=/ibiscostorage/adosi/output_acdc_1000ep_afno_deep_sup_light_no_group_new_heads
#depths = [3, 4, 6, 3] embed_dims=[64, 128, 320, 512]
#CHECKPOINT_PATH=/ibiscostorage/adosi/output_acdc_1000ep_afno_deep_sup_light

#depths = [3, 4, 6, 3] embed_dims=[64, 128, 320, 512] group = 64
#CHECKPOINT_PATH=/ibiscostorage/adosi/output_acdc_1000ep_afno_deep_sup_light_with_group
export PYTHONPATH=./
export RESULTS_FOLDER="$CHECKPOINT_PATH"
export unetr_pp_preprocessed="$DATASET_PATH"/unetr_pp_raw/unetr_pp_raw_data/Task01_ACDC
export unetr_pp_raw_data_base="$DATASET_PATH"/unetr_pp_raw

python unetr_pp/run/run_training.py 3d_fullres amber_trainer_acdc_afno_ds 1 0