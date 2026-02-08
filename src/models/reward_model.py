"""
Reward model architecture for human preference alignment.

Extends a LLaMA causal LM with a scalar reward head that maps the final hidden
state to a single reward value. The training objective combines:
  - A contrastive reward loss (BCE on chosen vs. rejected reward difference)
  - A language modeling regularization loss (cross-entropy on the chosen response)

Reference: LLMBook Chapter 8.1 - Reward Model Training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaForCausalLM, LlamaConfig


class LlamaRewardModel(LlamaForCausalLM):
    """LLaMA-based reward model with a scalar reward head.

    Inherits the full LLaMA architecture and adds a linear projection that
    maps the final hidden state to a single scalar reward. Trained with a
    contrastive loss on (chosen, rejected) pairs plus LM regularization.

    Args:
        config: LlamaConfig with model hyperparameters.
    """

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__(config)
        self.reward_head = nn.Linear(config.hidden_size, 1, bias=False)

    def _forward_rmloss(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        """Compute per-position reward logits for an input sequence.

        Args:
            input_ids: Token IDs of shape (batch_size, seq_len).
            attention_mask: Attention mask of shape (batch_size, seq_len).

        Returns:
            Reward logits of shape (batch_size, seq_len).
        """
        output = self.model.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        )
        logits = self.reward_head(output.last_hidden_state).squeeze(-1)
        return logits

    def _forward_lmloss(
        self,
        prompt_ids: torch.LongTensor,
        lm_attn_mask: torch.Tensor,
        response_ids: torch.LongTensor,
    ) -> torch.Tensor:
        """Compute language modeling loss as a regularization term.

        Uses standard cross-entropy on the chosen response to prevent the
        reward model from forgetting language understanding.

        Args:
            prompt_ids: Concatenated prompt + response token IDs.
            lm_attn_mask: Attention mask for prompt_ids.
            response_ids: Target token IDs for cross-entropy computation.

        Returns:
            Scalar cross-entropy loss.
        """
        outputs = self.model.forward(
            input_ids=prompt_ids,
            attention_mask=lm_attn_mask,
            return_dict=True,
            use_cache=False,
        )
        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)
        loss_fct = nn.CrossEntropyLoss()
        logits = logits.view(-1, self.config.vocab_size)
        response_ids = response_ids.view(-1)
        loss = loss_fct(logits, response_ids)
        return loss

    def forward(
        self,
        sent1_idx: torch.LongTensor,
        attention_mask_1: torch.Tensor,
        sent2_idx: torch.LongTensor,
        attention_mask_2: torch.Tensor,
        labels: torch.Tensor,
        prompt_ids: torch.LongTensor,
        lm_attn_mask: torch.Tensor,
        response_ids: torch.LongTensor,
        **kwargs,
    ) -> torch.Tensor:
        """Compute combined reward + LM regularization loss.

        Args:
            sent1_idx: Token IDs for prompt + chosen response.
            attention_mask_1: Attention mask for sent1_idx.
            sent2_idx: Token IDs for prompt + rejected response.
            attention_mask_2: Attention mask for sent2_idx.
            labels: Binary labels (0 = chosen is in sent1_idx).
            prompt_ids: Concatenated prompt + chosen response token IDs.
            lm_attn_mask: Attention mask for prompt_ids.
            response_ids: Target token IDs for LM loss computation.

        Returns:
            Combined scalar loss = rm_loss + lm_loss.
        """
        # Compute reward for chosen (positive) response
        reward0 = self._forward_rmloss(
            input_ids=sent1_idx,
            attention_mask=attention_mask_1,
        )
        # Compute reward for rejected (negative) response
        reward1 = self._forward_rmloss(
            input_ids=sent2_idx,
            attention_mask=attention_mask_2,
        )
        # Contrastive reward loss: BCE on reward difference
        logits = reward0 - reward1
        rm_loss = F.binary_cross_entropy_with_logits(
            logits, labels.to(logits.dtype), reduction="mean"
        )
        # LM regularization loss
        lm_loss = self._forward_lmloss(prompt_ids, lm_attn_mask, response_ids)
        # Combined loss
        loss = rm_loss + lm_loss
        return loss
