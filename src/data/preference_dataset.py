"""
Preference data loading and processing for DPO training.

Loads preference datasets (e.g., Anthropic HH-RLHF) and transforms them into
the (prompt, chosen, rejected) format required by TRL's DPOTrainer.

Reference: LLMBook Chapter 8.2 - DPO Training
"""

import logging
from typing import Any

from datasets import Dataset, load_dataset

logger = logging.getLogger(__name__)


def split_prompt_and_responses_hh(sample: dict[str, Any]) -> dict[str, str]:
    """Split an Anthropic HH-RLHF sample into prompt, chosen, and rejected.

    Finds the last ``\\n\\nAssistant:`` delimiter in the chosen text, uses
    everything before (and including) it as the prompt, then extracts the
    chosen and rejected response suffixes.

    Args:
        sample: A dict with ``chosen`` and ``rejected`` keys, each containing
            the full conversation including the shared prompt.

    Returns:
        Dict with ``prompt``, ``chosen``, and ``rejected`` keys where the
        prompt has been factored out.

    Raises:
        AssertionError: If the assistant delimiter is not found.
    """
    search_term = "\n\nAssistant:"
    search_term_idx = sample["chosen"].rfind(search_term)
    assert search_term_idx != -1, (
        f"Prompt and response does not contain '{search_term}'"
    )
    prompt = sample["chosen"][: search_term_idx + len(search_term)]
    return {
        "prompt": prompt,
        "chosen": sample["chosen"][len(prompt):],
        "rejected": sample["rejected"][len(prompt):],
    }


def get_preference_data(
    split: str = "train",
    data_path: str = "Anthropic/hh-rlhf",
) -> Dataset:
    """Load and process a preference dataset for DPO training.

    Args:
        split: Dataset split to load (e.g., ``"train"``, ``"test"``).
        data_path: HuggingFace dataset path or local directory.

    Returns:
        A ``Dataset`` with columns: ``prompt``, ``chosen``, ``rejected``.
    """
    logger.info("Loading preference dataset from '%s' (split=%s)", data_path, split)
    dataset = load_dataset(split=split, path=data_path)
    logger.info("Processing %d examples into DPO format", len(dataset))
    dataset = dataset.map(split_prompt_and_responses_hh)
    logger.info("Dataset ready: %d examples", len(dataset))
    return dataset
