#!/usr/bin/env python3
"""
Train a reward model for human preference alignment.

The reward model extends a LLaMA-based LM with a scalar reward head.
It is trained with a contrastive loss on preference pairs plus LM regularization.

Usage:
    python scripts/train_reward_model.py \
        --model_name_or_path meta-llama/Llama-2-7b-hf \
        --output_dir outputs/reward-model \
        --num_train_epochs 1 \
        --per_device_train_batch_size 4 \
        --learning_rate 1e-5
"""

import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.reward_model import LlamaRewardModel


def main() -> None:
    logger.info("=== Reward Model Training ===")
    logger.info(
        "This script demonstrates the LlamaRewardModel architecture. "
        "To train a reward model, integrate it with your training loop "
        "and preference dataset."
    )
    logger.info("")
    logger.info("LlamaRewardModel architecture:")
    logger.info("  - Base: LlamaForCausalLM (full LLaMA architecture)")
    logger.info("  - Added: reward_head = Linear(hidden_size, 1, bias=False)")
    logger.info("  - Loss: BCE(reward_chosen - reward_rejected) + CrossEntropy(LM)")
    logger.info("")
    logger.info("Example instantiation:")
    logger.info("  from transformers import LlamaConfig")
    logger.info("  from src.models.reward_model import LlamaRewardModel")
    logger.info("")
    logger.info("  config = LlamaConfig.from_pretrained('meta-llama/Llama-2-7b-hf')")
    logger.info("  reward_model = LlamaRewardModel(config)")
    logger.info("")
    logger.info(
        "For a complete DPO training workflow (which does not require a "
        "separate reward model), use: python scripts/train_dpo.py --help"
    )


if __name__ == "__main__":
    main()
