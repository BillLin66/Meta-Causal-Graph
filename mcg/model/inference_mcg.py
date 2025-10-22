import torch
import torch.nn.functional as F

from .inference_ours_masking import InferenceOursMask
from .inference_utils import forward_network, reset_layer
from loguru import logger


class InferenceMCG(InferenceOursMask):
    def __init__(self, encoder, params):
        super(InferenceMCG, self).__init__(encoder, params)
        self.count = 0

    def update(self, obses, actions, next_obses, eval=False):
        self.is_eval = eval
        assert not self.training == self.is_eval
        features = self.encoder(obses)
        next_features = self.encoder(next_obses)
        pred_next_dist = self.forward_with_feature(features, actions)

        masked_pred_loss = self.prediction_loss_from_dist(pred_next_dist, next_features)
        masked_pred_loss = masked_pred_loss.mean()
        full_pred_loss = torch.zeros_like(masked_pred_loss)
        loss = full_pred_loss + masked_pred_loss
        loss_detail = {"pred_loss": masked_pred_loss, 
                       "full_pred_loss": full_pred_loss
        }
        action_single = actions[:, 0, :].unsqueeze(dim=-1)
        next_features_stack_single = torch.stack(next_features)[:, :, 0, :]
        local_masks, log_probs = self.get_local_mask(features, action_single, training=True)
        diff = torch.abs(next_features_stack_single - torch.stack(features)).sum(dim=-1)
        changed_nodes = (diff < 1e-3).nonzero(as_tuple=True)
        batch_indices = changed_nodes[0]
        node_indices = changed_nodes[1]
        action_taken = action_single[node_indices].long() // self.params.env_params.chemical_env_params.num_colors
        selected_log_probs = log_probs[0, node_indices, batch_indices, action_taken.squeeze(dim=-1)]
        log_probs_mean = self.params.inference_params.causal_coef * selected_log_probs.mean()
        loss_detail['log_probs_mean'] = log_probs_mean / (self.params.inference_params.causal_coef + 1e-8)
        
        if self.learn_codebook:
            ours_loss = self.local_causal_model.total_loss() + log_probs_mean
            loss = loss + ours_loss
            loss_detail['reg_loss']= self.local_causal_model.reg_loss.mean()
            loss_detail['vq_loss']= self.local_causal_model.vq_loss.mean()
            loss_detail['commit_loss']= self.local_causal_model.commit_loss.mean()

        if not eval:
            self.backprop(loss, loss_detail)
        self.count += 1

        return loss_detail
    
    def get_local_mask(self, feature, actions, training=True):
        # logger.info(f"features: {len(feature)}, features[0]: {feature[0].shape}")
        # logger.info(f"actions: {actions.shape}")
        if not self.continuous_action:
            actions = F.one_hot(actions.squeeze(dim=-1), self.action_dim).float()
        actions = torch.unbind(actions, dim=-2)
        
        local_masks = []
        log_probs = []
        current_pred_step = 0
        for action in actions:
            action_feature = self.extract_action_feature(action)
            state_feature = self.extract_state_feature(feature)

            bs = state_feature.size(1)
            local_mask, prob = self.local_causal_model(state_feature, action_feature, current_pred_step, training=training)
            local_masks.append(local_mask)
            log_probs.append(torch.log(prob + 1e-3))
            current_pred_step += 1
        local_masks = torch.stack(local_masks)
        log_probs = torch.stack(log_probs)
        
        return local_masks, log_probs

    def eval_local_mask(self, obses, actions):
        features = self.encoder(obses)
        if len(actions.shape) < 2:
            # logger.info(f"actions: {actions.shape}")
            actions = actions.view(-1, 1, 1)
        local_masks, log_probs = self.get_local_mask(features, actions, training=False)
        return local_masks, log_probs
