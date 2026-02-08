# DPO Alignment

> Train language models to align with human preferences using Direct Preference Optimization (DPO) and reward modeling.

## Overview

### What is this?

This project implements the human alignment stage of LLM development. After a language model has been pre-trained and fine-tuned on instructions, it needs to learn which responses humans actually prefer. This workflow trains a model to produce more helpful, harmless, and honest outputs by learning directly from human preference comparisons.

### Why use this?

Without alignment, language models may generate technically fluent text that is unhelpful, unsafe, or not what users want. Traditional RLHF (Reinforcement Learning from Human Feedback) requires training a separate reward model, then running a complex RL loop (PPO). DPO simplifies this by directly optimizing the language model on preference pairs — no reward model or RL loop needed at training time.

### When to use this?

Use this workflow after supervised fine-tuning (SFT) when you have a preference dataset containing pairs of (preferred, rejected) responses for the same prompts.

**Example use cases:**
- Aligning a chat model to prefer helpful and safe responses over harmful ones
- Improving response quality using human preference annotations
- Fine-tuning with the Anthropic HH-RLHF dataset or similar preference datasets

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+
- GPU with 16GB+ VRAM (for 7B parameter models; adjust for larger models)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-llmbook-zh-llmbook-zh-github-io-dpo-alignment.git
cd workflow-llmbook-zh-llmbook-zh-github-io-dpo-alignment
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run DPO training with default settings
python scripts/train_dpo.py \
    --model_name_or_path yulan-team/YuLan-Chat-12B-v3 \
    --data_path Anthropic/hh-rlhf \
    --output_dir outputs/dpo-alignment \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --learning_rate 5e-7 \
    --bf16
```

---

## Project Structure

```
workflow-llmbook-zh-llmbook-zh-github-io-dpo-alignment/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── reward_model.py     # LlamaRewardModel with scalar reward head
│   ├── data/
│   │   ├── __init__.py
│   │   └── preference_dataset.py  # HH-RLHF data loading and processing
│   ├── training/
│   │   ├── __init__.py
│   │   ├── model_loader.py     # Policy + reference model loading
│   │   └── dpo_trainer.py      # DPO training loop wrapper
│   └── utils/
│       ├── __init__.py
│       └── config.py           # YAML config loader
├── scripts/
│   ├── train_dpo.py            # Main DPO training entry point
│   ├── train_reward_model.py   # Reward model architecture demo
│   └── evaluate.py             # Preference win-rate evaluation
└── tests/
    ├── __init__.py
    └── test_preference_dataset.py
```

**Why this structure?** This is an ML training workflow, so the code is organized by responsibility: `models/` for architectures, `data/` for dataset processing, `training/` for the training loop and model loading, and `scripts/` for executable entry points. This matches standard conventions in ML projects and keeps each concern isolated.

---

## Configuration

The `config/default.yaml` file contains all configurable parameters. You can also pass parameters directly via CLI arguments to `scripts/train_dpo.py`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model_name_or_path` | HuggingFace model ID or local path to an SFT model | — |
| `data_path` | HuggingFace dataset path for preference data | `Anthropic/hh-rlhf` |
| `beta` | DPO loss temperature (higher = less divergence from reference) | `0.1` |
| `model_max_length` | Maximum sequence length | `512` |
| `bf16` | Use BF16 mixed precision | `true` |
| `learning_rate` | Learning rate | `5e-7` |
| `num_train_epochs` | Number of training epochs | `1` |
| `per_device_train_batch_size` | Batch size per GPU | `4` |

---

## Detailed Usage

### Step-by-Step Guide

The DPO alignment workflow consists of four steps:

#### Step 1: Reward Model Architecture

The `LlamaRewardModel` extends `LlamaForCausalLM` with a scalar reward head (`Linear(hidden_size, 1)`). It computes:
- **Contrastive loss**: BCE on the reward difference between chosen and rejected responses
- **LM regularization**: Cross-entropy on the chosen response to preserve language understanding

```python
from src.models.reward_model import LlamaRewardModel
from transformers import LlamaConfig

config = LlamaConfig.from_pretrained("meta-llama/Llama-2-7b-hf")
reward_model = LlamaRewardModel(config)
```

#### Step 2: Preference Data Preparation

Processes datasets in the Anthropic HH-RLHF format into `(prompt, chosen, rejected)` triples:

```python
from src.data.preference_dataset import get_preference_data

dataset = get_preference_data(split="train", data_path="Anthropic/hh-rlhf")
# Dataset columns: prompt, chosen, rejected
```

#### Step 3: Model and Reference Model Loading

Loads two copies of the SFT model — one trainable (policy) and one frozen (reference):

```python
from src.training.model_loader import load_policy_and_reference_models

model, model_ref, tokenizer = load_policy_and_reference_models(
    model_name_or_path="yulan-team/YuLan-Chat-12B-v3",
    model_max_length=512,
)
```

#### Step 4: DPO Training

Runs the DPO training loop using TRL's `DPOTrainer`:

```bash
python scripts/train_dpo.py \
    --model_name_or_path yulan-team/YuLan-Chat-12B-v3 \
    --data_path Anthropic/hh-rlhf \
    --beta 0.1 \
    --output_dir outputs/dpo-alignment
```

### Evaluation

After training, evaluate the win rate on a held-out test set:

```bash
python scripts/evaluate.py \
    --model_path outputs/dpo-alignment/checkpoint-final \
    --data_path Anthropic/hh-rlhf \
    --split test \
    --max_samples 500
```

### Advanced Options

```bash
# Multi-GPU training with accelerate
accelerate launch scripts/train_dpo.py \
    --model_name_or_path yulan-team/YuLan-Chat-12B-v3 \
    --data_path Anthropic/hh-rlhf \
    --output_dir outputs/dpo-alignment \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --bf16

# View all available arguments
python scripts/train_dpo.py --help
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/
```

---

## References

- [LLMBook-zh (Source Repository)](https://github.com/LLMBook-zh/LLMBook-zh.github.io) — Chinese LLM textbook with code examples
- [Direct Preference Optimization (Paper)](https://arxiv.org/abs/2305.18290) — Rafailov et al., 2023
- [TRL Library Documentation](https://huggingface.co/docs/trl) — HuggingFace TRL for RLHF/DPO training
- [Anthropic HH-RLHF Dataset](https://huggingface.co/datasets/Anthropic/hh-rlhf) — Human preference dataset

---

## License

This project is for educational purposes, based on the LLMBook-zh textbook.
