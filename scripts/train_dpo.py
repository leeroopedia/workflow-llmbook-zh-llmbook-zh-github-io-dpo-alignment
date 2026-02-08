#!/usr/bin/env python3
"""
Train a language model with Direct Preference Optimization (DPO).

Loads a supervised fine-tuned model, prepares a preference dataset,
and runs DPO training using TRL's DPOTrainer.

Usage:
    # Using HuggingFace-style CLI arguments:
    python scripts/train_dpo.py \
        --model_name_or_path yulan-team/YuLan-Chat-12B-v3 \
        --data_path Anthropic/hh-rlhf \
        --beta 0.1 \
        --output_dir outputs/dpo-alignment \
        --num_train_epochs 1 \
        --per_device_train_batch_size 4 \
        --learning_rate 5e-7 \
        --bf16

    # Using a YAML config file:
    python scripts/train_dpo.py --config config/default.yaml
"""

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

from transformers import HfArgumentParser, TrainingArguments
from transformers.hf_argparser import HfArg

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preference_dataset import get_preference_data
from src.training.dpo_trainer import run_dpo_training
from src.training.model_loader import load_policy_and_reference_models
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class Arguments(TrainingArguments):
    """DPO training arguments extending HuggingFace TrainingArguments."""

    model_name_or_path: str = HfArg(
        default=None,
        help="HuggingFace model ID or local path to a supervised fine-tuned model.",
    )
    data_path: str = HfArg(
        default=None,
        help="HuggingFace dataset path for preference data (e.g., Anthropic/hh-rlhf).",
    )
    model_max_length: int = HfArg(
        default=512,
        help="Maximum sequence length.",
    )
    bf16: bool = HfArg(
        default=True,
        help="Whether to use BF16 mixed precision.",
    )
    beta: float = HfArg(
        default=0.1,
        help="DPO loss temperature. Higher beta = less divergence from reference.",
    )


def main() -> None:
    parser = HfArgumentParser(Arguments)
    args: Arguments = parser.parse_args_into_dataclasses()[0]

    if args.model_name_or_path is None:
        logger.error("--model_name_or_path is required")
        sys.exit(1)
    if args.data_path is None:
        logger.error("--data_path is required")
        sys.exit(1)

    logger.info("=== DPO Alignment Training ===")
    logger.info("Model: %s", args.model_name_or_path)
    logger.info("Dataset: %s", args.data_path)
    logger.info("Beta: %.4f", args.beta)
    logger.info("Max length: %d", args.model_max_length)

    # Step 1: Load policy model, reference model, and tokenizer
    model, model_ref, tokenizer = load_policy_and_reference_models(
        model_name_or_path=args.model_name_or_path,
        model_max_length=args.model_max_length,
    )

    # Step 2: Prepare preference dataset
    train_dataset = get_preference_data(split="train", data_path=args.data_path)

    # Step 3: Run DPO training
    dpo_trainer = run_dpo_training(
        model=model,
        ref_model=model_ref,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=args,
        beta=args.beta,
    )

    # Step 4: Save final model
    final_output_dir = str(Path(args.output_dir) / "checkpoint-final")
    logger.info("Saving final model to %s", final_output_dir)
    dpo_trainer.save_model(final_output_dir)
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
