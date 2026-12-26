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

"""Released Synapse trainer. Shared data and checkpoint handling lives in training.trainer."""

from functools import partial

import torch
from torch import nn

from unetr_pp.network_architecture.synapse.amber_afno_ds import AmberThreeDimAFNODS
from unetr_pp.training.trainer import Trainer
from unetr_pp.utilities.nd_softmax import softmax_helper


class amber_trainer_synapse_afno_ds(Trainer):
    def __init__(
        self,
        plans_file,
        fold,
        output_folder=None,
        dataset_directory=None,
        batch_dice=True,
        stage=None,
        unpack_data=True,
        deterministic=True,
        fp16=False,
    ):
        super().__init__(
            plans_file,
            fold,
            output_folder,
            dataset_directory,
            batch_dice,
            stage,
            unpack_data,
            deterministic,
            fp16,
        )
        self.crop_size = self.plans["plans_per_stage"][self.stage]["patch_size"]
        self.input_channels = self.plans["num_modalities"]
        self.num_classes = self.plans["num_classes"] + 1
        self.num_heads = [6, 12, 24, 48]
        self.deep_supervision = True

    def initialize_network(self):
        self.network = AmberThreeDimAFNODS(
            in_chans=self.input_channels,
            num_classes=self.num_classes,
            img_size=tuple(self.crop_size),
            num_heads=self.num_heads,
            mlp_ratios=[4, 4, 4, 4],
            qkv_bias=False,
            qk_scale=None,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.1,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            depths=[3, 3, 3, 3],
            embed_dims=[64, 128, 320, 512],
            sr_ratios=[8, 4, 2, 1],
            do_ds=self.deep_supervision,
        )
        self.network.inference_apply_nonlin = softmax_helper

    def initialize_optimizer_and_scheduler(self):
        assert self.network is not None, "self.initialize_network must be called first"
        self.optimizer = torch.optim.SGD(
            self.network.parameters(),
            self.initial_lr,
            weight_decay=self.weight_decay,
            momentum=0.95,
            nesterov=True,
        )
        self.lr_scheduler = None
