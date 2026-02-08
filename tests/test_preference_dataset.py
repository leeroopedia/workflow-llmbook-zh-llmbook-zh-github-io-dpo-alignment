"""Tests for preference data processing."""

from src.data.preference_dataset import split_prompt_and_responses_hh


def test_split_prompt_and_responses_hh() -> None:
    """Verify that prompt/chosen/rejected are correctly split."""
    sample = {
        "chosen": (
            "\n\nHuman: What is DPO?\n\nAssistant: DPO stands for "
            "Direct Preference Optimization."
        ),
        "rejected": (
            "\n\nHuman: What is DPO?\n\nAssistant: I don't know."
        ),
    }
    result = split_prompt_and_responses_hh(sample)

    assert result["prompt"] == "\n\nHuman: What is DPO?\n\nAssistant:"
    assert result["chosen"] == " DPO stands for Direct Preference Optimization."
    assert result["rejected"] == " I don't know."


def test_split_multi_turn() -> None:
    """Verify splitting works with multi-turn conversations."""
    sample = {
        "chosen": (
            "\n\nHuman: Hi\n\nAssistant: Hello!\n\nHuman: What is RL?"
            "\n\nAssistant: RL is reinforcement learning."
        ),
        "rejected": (
            "\n\nHuman: Hi\n\nAssistant: Hello!\n\nHuman: What is RL?"
            "\n\nAssistant: Not sure."
        ),
    }
    result = split_prompt_and_responses_hh(sample)

    # Should split at the LAST Assistant: delimiter
    expected_prompt = (
        "\n\nHuman: Hi\n\nAssistant: Hello!\n\nHuman: What is RL?"
        "\n\nAssistant:"
    )
    assert result["prompt"] == expected_prompt
    assert result["chosen"] == " RL is reinforcement learning."
    assert result["rejected"] == " Not sure."
