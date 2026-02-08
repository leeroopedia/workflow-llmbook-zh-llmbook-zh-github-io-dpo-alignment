"""
Model and tokenizer loading for DPO alignment.

Loads two copies of a supervised fine-tuned model: a trainable policy model
and a frozen reference model. The reference model prevents the policy from
diverging too far during DPO optimization.

Reference: LLMBook Chapter 8.2 - DPO Training (Step 3)
"""

import logging
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def load_policy_and_reference_models(
    model_name_or_path: str,
    model_max_length: int = 512,
    torch_dtype: Any = None,
) -> tuple[PreTrainedModel, PreTrainedModel, PreTrainedTokenizer]:
    """Load the policy model, frozen reference model, and tokenizer.

    The reference model is an exact copy of the policy model with all
    parameters frozen and set to eval mode.

    Args:
        model_name_or_path: HuggingFace model ID or local path.
        model_max_length: Maximum sequence length for the tokenizer.
        torch_dtype: Optional dtype override (e.g., ``torch.bfloat16``).

    Returns:
        Tuple of (policy_model, reference_model, tokenizer).
    """
    load_kwargs: dict[str, Any] = {}
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype

    logger.info("Loading policy model from '%s'", model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)

    logger.info("Loading reference model from '%s'", model_name_or_path)
    model_ref = AutoModelForCausalLM.from_pretrained(model_name_or_path, **load_kwargs)

    # Freeze reference model
    model_ref.eval()
    for param in model_ref.parameters():
        param.requires_grad = False
    logger.info("Reference model frozen (eval mode, no gradients)")

    logger.info("Loading tokenizer from '%s'", model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        model_max_length=model_max_length,
        padding_side="right",
        add_eos_token=True,
    )

    return model, model_ref, tokenizer
