import numpy as np

import torch
import torch.nn as nn
from torch.distributions.one_hot_categorical import OneHotCategorical
from typing import Optional, List

from .inference import Inference


class InferenceMLP(Inference):
    """Original MLP‑based inference network (unchanged)."""

    def __init__(self, encoder, params):
        self.mlp_params = params.inference_params.mlp_params
        super(InferenceMLP, self).__init__(encoder, params)

    def init_model(self):
        params = self.params
        mlp_params = self.mlp_params

        self.continuous_state = params.continuous_state

        self.action_dim = action_dim = params.action_dim
        self.feature_dim = feature_dim = self.encoder.feature_dim
        self.feature_inner_dim = feature_inner_dim = self.params.feature_inner_dim
        self.num_action_variable = params.num_action_variable

        if self.continuous_state:
            in_dim = feature_dim + action_dim
            final_dim = 2 * feature_dim if self.learn_std else feature_dim
        else:
            in_dim = np.sum(feature_inner_dim) + action_dim
            final_dim = (
                np.sum(feature_inner_dim)
                + np.sum(feature_inner_dim == 1)
            )

        fcs = nn.Sequential()
        for idx, out_dim in enumerate(mlp_params.fc_dims):
            fcs.add_module(f"fc_{idx}", nn.Linear(in_dim, out_dim))
            fcs.add_module(f"relu_{idx}", nn.ReLU())
            in_dim = out_dim
        fcs.append(nn.Linear(in_dim, final_dim))

        self.fcs = fcs

    def forward_step(self, feature, action):
        if not self.continuous_state:
            feature_copy = feature
            feature = torch.cat(feature, dim=-1)

        inputs = torch.cat([feature, action], dim=-1)
        dist = self.fcs(inputs)

        if self.continuous_state:
            if self.learn_std:
                mu, log_std = torch.split(dist, int(self.feature_dim), dim=-1)
            else:
                mu = dist
                log_std = torch.zeros_like(mu)
            return self.normal_helper(mu, feature, log_std)
        else:
            split_sections = [
                2 if feature_i_inner_dim == 1 else feature_i_inner_dim
                for feature_i_inner_dim in self.feature_inner_dim
            ]
            raw_dist = torch.split(dist, split_sections, dim=-1)

            dist = []
            for base_i, feature_i_inner_dim, dist_i in zip(
                feature_copy, self.feature_inner_dim, raw_dist
            ):
                dist_i = dist_i.squeeze(dim=0)
                if feature_i_inner_dim == 1:
                    mu, log_std = torch.split(dist_i, 1, dim=-1)
                    dist.append(self.normal_helper(mu, base_i, log_std))
                else:
                    dist.append(OneHotCategorical(logits=dist_i))
            return dist


class InferenceSANDyMixture(InferenceMLP):
    """MLP‑based inference network augmented with SANDy‑Mixture masking.

    Follows Appendix D.1 of *Biases, Invariances and Generalization*.
    We do **not** call `torch.autograd.functional.jacobian`; instead we build
    an element‑wise upper bound on the Jacobian via absolute weight products:
        \hat{J} = |W_L| @ … @ |W_1|.
    A threshold \tau binarises \hat{J} into a dependency mask indicating which
    input dimensions can influence each output dimension.  The mask can be
    queried at runtime or stored for later CoDA decomposition.
    """

    def __init__(self, encoder, params):
        super().__init__(encoder, params)
        # configurable threshold; default 1e‑3 if not supplied in cfg
        self.tau = getattr(self.mlp_params, "sandy_tau", 1e-3)
        # buffer so it moves with .to(device) and is saved in checkpoints
        self.register_buffer("sandy_mask", torch.empty(0))

    # ---------------------------------------------------------------------
    #                    SANDy‑Mixture connectivity utilities
    # ---------------------------------------------------------------------
    @torch.no_grad()
    def _jacobian_upper_bound(self) -> torch.Tensor:
        """Return |W_L| @ … @ |W_1| without allocating full Jacobian."""
        weights = [m.weight.abs() for m in self.fcs if isinstance(m, nn.Linear)]
        if not weights:
            raise RuntimeError("SANDyMixture: no Linear layers found in self.fcs")

        J_hat = weights[-1]
        for w in reversed(weights[:-1]):
            J_hat = J_hat @ w  # (out × _) · (_ × in) → out × in
        return J_hat

    @torch.no_grad()
    def compute_sandy_mask(self, tau: Optional[float] = None) -> torch.Tensor:
        """Compute & cache the boolean dependency mask with threshold *tau*."""
        if tau is None:
            tau = self.tau
        J_hat = self._jacobian_upper_bound()
        mask = J_hat > tau
        self.sandy_mask = mask  # cached as buffer
        return mask

    # Optional helper: discover connected components for CoDA grouping
    @torch.no_grad()
    def discover_groups(self, tau: Optional[float] = None) -> List[List[int]]:
        """Return input/output groups induced by the mask (undirected CC)."""
        mask = self.compute_sandy_mask(tau)
        out_dim, in_dim = mask.shape
        total = out_dim + in_dim
        adj = torch.zeros(total, total, dtype=torch.bool, device=mask.device)
        adj[:out_dim, out_dim:] = mask  # outputs → inputs
        adj[out_dim:, :out_dim] = mask.T  # inputs → outputs

        visited = torch.zeros(total, dtype=torch.bool, device=mask.device)
        groups: List[List[int]] = []
        for node in range(total):
            if visited[node]:
                continue
            stack = [node]
            visited[node] = True
            comp: List[int] = []
            while stack:
                v = stack.pop()
                comp.append(v)
                neighbours = torch.nonzero(adj[v]).flatten().tolist()
                for nb in neighbours:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            groups.append(comp)
        return groups

    # ---------------------------------------------------------------------
    #                         Forward interface
    # ---------------------------------------------------------------------
    def forward_step(self, feature, action, return_mask: bool = False, **kwargs):
        """Same as parent; optionally also return the current SANDy mask."""
        dist = super().forward_step(feature, action)
        if return_mask:
            mask = self.compute_sandy_mask()
            return dist, mask
        return dist
