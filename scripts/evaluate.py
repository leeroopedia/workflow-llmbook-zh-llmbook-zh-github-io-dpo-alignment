#!/usr/bin/env python3
"""
Evaluate a DPO-aligned model on a preference test set.

Computes win rate by comparing the log-probabilities of chosen vs. rejected
responses under the trained policy model.

Usage:
    python scripts/evaluate.py \
        --model_path outputs/dpo-alignment/checkpoint-final \
        --data_path Anthropic/hh-rlhf \
        --split test
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.preference_dataset import get_preference_data


def compute_log_prob(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    response: str,
    max_length: int = 512,
) -> float:
    """Compute the total log-probability of a response given a prompt.

    Args:
        model: The language model.
        tokenizer: The tokenizer.
        prompt: The prompt text.
        response: The response text to score.
        max_length: Maximum sequence length.

    Returns:
        Total log-probability of the response tokens.
    """
    full_text = prompt + response
    inputs = tokenizer(
        full_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    ).to(model.device)

    prompt_inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )
    prompt_len = prompt_inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Shift logits and labels for next-token prediction
    shift_logits = logits[:, prompt_len - 1 : -1, :]
    shift_labels = inputs["input_ids"][:, prompt_len:]

    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_log_probs = log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)

    return token_log_probs.sum().item()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the DPO-trained model checkpoint.",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="Anthropic/hh-rlhf",
        help="HuggingFace dataset path for preference data.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Dataset split to evaluate on.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=500,
        help="Maximum number of samples to evaluate.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="Maximum sequence length.",
    )
    args = parser.parse_args()

    logger.info("=== DPO Model Evaluation ===")
    logger.info("Model: %s", args.model_path)
    logger.info("Dataset: %s (split=%s)", args.data_path, args.split)

    # Load model and tokenizer
    logger.info("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # Load evaluation dataset
    dataset = get_preference_data(split=args.split, data_path=args.data_path)

    n_samples = min(len(dataset), args.max_samples)
    wins = 0

    logger.info("Evaluating %d samples...", n_samples)
    for i in range(n_samples):
        sample = dataset[i]
        chosen_lp = compute_log_prob(
            model, tokenizer, sample["prompt"], sample["chosen"], args.max_length,
        )
        rejected_lp = compute_log_prob(
            model, tokenizer, sample["prompt"], sample["rejected"], args.max_length,
        )
        if chosen_lp > rejected_lp:
            wins += 1

        if (i + 1) % 100 == 0:
            logger.info(
                "Progress: %d/%d | Win rate so far: %.2f%%",
                i + 1,
                n_samples,
                100.0 * wins / (i + 1),
            )

    win_rate = 100.0 * wins / n_samples
    logger.info("=== Results ===")
    logger.info("Win rate: %.2f%% (%d/%d)", win_rate, wins, n_samples)


if __name__ == "__main__":
    main()
