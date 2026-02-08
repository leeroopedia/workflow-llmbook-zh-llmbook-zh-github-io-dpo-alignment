"""
DPO training loop using TRL's DPOTrainer.

Trains the policy model using the DPO objective, which directly optimizes
the language model policy on preference pairs without requiring a separate
reward model or RL training loop at training time.

Reference: LLMBook Chapter 8.2 - DPO Training (Step 4)
"""

import logging

from transformers import PreTrainedModel, PreTrainedTokenizer, TrainingArguments
from datasets import Dataset
from trl import DPOTrainer

logger = logging.getLogger(__name__)


def run_dpo_training(
    model: PreTrainedModel,
    ref_model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    train_dataset: Dataset,
    args: TrainingArguments,
    beta: float = 0.1,
) -> DPOTrainer:
    """Run DPO training on a preference dataset.

    Args:
        model: The trainable policy model.
        ref_model: The frozen reference model.
        tokenizer: Tokenizer shared by both models.
        train_dataset: Dataset with ``prompt``, ``chosen``, ``rejected`` columns.
        args: HuggingFace TrainingArguments.
        beta: DPO loss temperature. Higher values penalize divergence from
            the reference model more strongly. Default: 0.1.

    Returns:
        The DPOTrainer instance after training completes.
    """
    logger.info(
        "Initializing DPOTrainer (beta=%.4f, epochs=%d, lr=%.2e)",
        beta,
        args.num_train_epochs,
        args.learning_rate,
    )

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=ref_model,
        args=args,
        beta=beta,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
    )

    logger.info("Starting DPO training")
    dpo_trainer.train()
    logger.info("DPO training completed")

    dpo_trainer.save_state()
    logger.info("Trainer state saved")

    return dpo_trainer
