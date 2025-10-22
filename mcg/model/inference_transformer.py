import numpy as np

import torch
import torch.nn as nn
from torch.distributions.one_hot_categorical import OneHotCategorical

from .inference import Inference

class InferenceTransformer(Inference):
    def __init__(self, encoder, params):
        self.transformer_params = params.inference_params.transformer_params
        super(InferenceTransformer, self).__init__(encoder, params)

    def init_model(self):
        params = self.params
        transformer_params = self.transformer_params

        self.continuous_state = continuous_state = params.continuous_state

        self.action_dim = action_dim = params.action_dim
        self.feature_dim = feature_dim = self.encoder.feature_dim
        self.feature_inner_dim = feature_inner_dim = self.params.feature_inner_dim
        self.num·_action_variable = params.num_action_variable

        if continuous_state:
            in_dim = feature_dim + action_dim
            if self.learn_std:
                final_dim = 2 * feature_dim
            else:
                final_dim = feature_dim
        else:
            in_dim = np.sum(feature_inner_dim) + action_dim
            final_dim = np.sum(feature_inner_dim) + np.sum(feature_inner_dim == 1)

        print(f"nheads: {transformer_params.nhead}, in_dim: {in_dim}")
        # Transformer requires d_model to be divisible by nhead. Compute a d_model
        # that is the smallest multiple of nhead >= in_dim and add a projection
        # layer when needed.
        nhead = transformer_params.nhead
        # ensure positive integer
        if in_dim <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        # smallest multiple of nhead greater or equal to in_dim
        d_model = int(np.ceil(in_dim / nhead) * nhead)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=transformer_params.dim_feedforward,
            dropout=transformer_params.dropout,
            activation='relu',
            batch_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_params.num_layers)

        # If d_model != in_dim, project inputs to d_model before the transformer
        if d_model != in_dim:
            self.input_proj = nn.Linear(in_dim, d_model)
        else:
            self.input_proj = None

        # final layer maps from d_model to desired final_dim
        self.final_layer = nn.Linear(d_model, final_dim)

    def forward_step(self, feature, action):
        if not self.continuous_state:
            feature_copy = feature
            feature = torch.cat(feature, dim=-1)

        inputs = torch.cat([feature, action], dim=-1)
        # Transformer expects input shape: (seq_len, batch, d_model)
        # Here, treat batch as seq_len=1
        transformer_input = inputs.unsqueeze(0)

        # project to d_model if necessary
        if getattr(self, 'input_proj', None) is not None:
            # input_proj expects last-dim features; transformer_input shape is (1, batch, in_dim)
            # apply projection on the last dim
            seq, batch, _ = transformer_input.shape
            proj_in = transformer_input.view(seq * batch, -1)
            proj_out = self.input_proj(proj_in)
            transformer_input = proj_out.view(seq, batch, -1)
        transformer_output = self.transformer(transformer_input)
        dist = self.final_layer(transformer_output.squeeze(0))

        if self.continuous_state:
            if self.learn_std:
                mu, log_std = torch.split(dist, int(self.feature_dim), dim=-1)
            else:
                mu = dist
                log_std = torch.zeros_like(mu)
            return self.normal_helper(mu, feature, log_std)
        else:
            split_sections = [2 if feature_i_inner_dim == 1 else feature_i_inner_dim
                              for feature_i_inner_dim in self.feature_inner_dim]
            raw_dist = torch.split(dist, split_sections, dim=-1)

            dist = []
            for base_i, feature_i_inner_dim, dist_i in zip(feature_copy, self.feature_inner_dim, raw_dist):
                dist_i = dist_i.squeeze(dim=0)
                if feature_i_inner_dim == 1:
                    mu, log_std = torch.split(dist_i, 1, dim=-1)
                    dist.append(self.normal_helper(mu, base_i, log_std))
                else:
                    dist.append(OneHotCategorical(logits=dist_i))
            return dist