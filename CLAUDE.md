# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LeRobot fork customized for the **Piper robotic arm**. Forked from [huggingface/lerobot](https://github.com/huggingface/lerobot) with additions for Piper hardware support, PI0/PI05 policy fine-tuning, async inference, and ROS2 integration.

- **Upstream**: `https://github.com/huggingface/lerobot.git` (remote `upstream`)
- **Origin**: `git@gitee.com:tq-llm/lerobotpiper.git`
- **Main branch**: `piper` (not `main`)
- **Dev branch**: `dev`

## Development Setup

```bash
conda activate lerobot
pip install -e ".[dev,test,pi]"
# PI0/PI05 requires a custom transformers branch:
pip install "transformers @ git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi"
```

## Common Commands

```bash
# Lint & format
ruff check src/ tests/                    # lint
ruff format src/ tests/                   # format
ruff check --fix src/ tests/              # auto-fix lint issues

# Type checking
mypy src/lerobot/

# Spell checking
typos src/ tests/

# Run all pre-commit hooks
pre-commit run --all-files

# Tests
pytest tests/                                          # all tests
pytest tests/policies/pi0_pi05/test_pi05.py            # single test file
pytest tests/policies/pi0_pi05/test_pi05.py -k "test_name" # single test
pytest tests/ -x                                       # stop on first failure

# Training
lerobot-train --policy.type=pi05 --dataset.repo_id=<repo> ...
# Evaluation
lerobot-eval --policy.path=<checkpoint_path> ...
```

## Code Style

- **Ruff** for linting and formatting (line-length=110, target Python 3.10)
- Lint rules: E, W, F, I (isort), B (bugbear), C4, T20 (no prints), N (naming), UP, SIM
- `E501` (line too long) and `T201` (print) are ignored
- **typos** for spell checking
- **bandit** for security analysis (skips B101, B311, B404, B603, B615)

## Architecture

### Source Layout (`src/lerobot/`)

| Module | Purpose |
|--------|---------|
| `policies/` | Policy implementations (ACT, Diffusion, PI0, PI05, SmolVLA, etc.) |
| `processor/` | Pre/post-processing pipelines (normalization, tokenization, delta actions) |
| `configs/` | Dataclass-based configs (`train.py`, `eval.py`, `policies.py`, `types.py`) |
| `datasets/` | LeRobotDataset format (Parquet + MP4), HuggingFace Hub integration |
| `robots/` | Hardware abstraction for robot arms |
| `cameras/` | Camera drivers (OpenCV, RealSense) |
| `motors/` | Motor drivers (Dynamixel, Feetech) |
| `teleoperators/` | Teleoperation device interfaces |
| `scripts/` | CLI entry points (`lerobot-train`, `lerobot-eval`, `lerobot-record`, etc.) |
| `async_inference/` | gRPC-based async inference for real-time control |
| `transport/` | gRPC transport layer |
| `envs/` | Gymnasium environment wrappers |
| `optim/` | Optimizer and scheduler configs |

### Policy Architecture

Each policy lives in `policies/<name>/` with three files:
- `configuration_<name>.py` — `PreTrainedConfig` dataclass with hyperparameters
- `modeling_<name>.py` — `PreTrainedPolicy` subclass with `forward()` (training) and `select_action()` (inference)
- `processor_<name>.py` (optional) — Custom `ProcessorStep` implementations

Policies register themselves via `@PreTrainedConfig.register_subclass("name")`.

### Processor Pipeline

The processor system (`processor/`) handles data transformation between raw observations and model inputs:
- `ProcessorStep` — atomic transformation (normalize, tokenize, pad, etc.)
- `PolicyProcessorPipeline` — chains steps into a pre-processor or post-processor
- Steps registered via `@ProcessorStepRegistry.register(name="...")`

Key flow: Raw obs → `RenameObservations` → `DimensionSelector` → `AbsoluteToRelative` → `Normalizer` → `Tokenizer` → `Device` → Model

### PI05 Model (Primary Focus)

PI05 uses a **dual-stream interleaved attention** architecture:
- **VLM (PaliGemma/Gemma 2B)**: processes images (SigLIP) + language tokens
- **Action Expert (Gemma 300M)**: processes noisy action tokens with adaRMS time conditioning
- Both share attention (QKV concatenated in sequence dimension) but have separate FFN layers per Transformer layer
- Uses **Flow Matching** (not diffusion) for action generation
- State is discretized into 256 bins and encoded as text in the language prompt

Key classes: `PI05Policy` → `PI05Pytorch` → `PaliGemmaWithExpertModel`

### Config System

Uses `draccus` for CLI argument parsing. Training configs are dataclasses in `configs/train.py`. CLI args map directly to dataclass fields:
```bash
lerobot-train --policy.type=pi05 --policy.chunk_size=50 --batch_size=8
```
