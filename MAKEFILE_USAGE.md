# Makefile Usage Guide

The Makefile provides convenient shortcuts for common project tasks.

## Quick Reference

### View Available Commands
```bash
make help
```

### Training & Self-Play

**Train Cycle 2** (uses the default `az_reference` config):
```bash
make train CYCLE=2
```

**Train with explicit config**:
```bash
make train CYCLE=2 CONFIG=phaseC_c2
```

**Train with custom arguments**:
```bash
make train CYCLE=2 ARGS="--learning_rate 0.0005 --batch_size 256"
```

**Run self-play**:
```bash
make self-play CYCLE=2
```

### Analysis & Evaluation

**Analyze self-play data**:
```bash
make analyze CYCLE=2
```

**Run debug checks**:
```bash
make debug CYCLE=2
```

**Arena evaluation** (compare two cycles over 100 colour-reversed openings):
```bash
make arena CANDIDATE_CYCLE=2 BASELINE_CYCLE=1
```

**Anchor evaluation** (one cycle against the fixed opponents: random, tactical, search):
```bash
make anchors CYCLE=1
```

Both use each cycle's `_last` checkpoint; add `CKPT=best` to evaluate `_best` instead.

**Training-length calibration** (held-out curve and anchor scores over many passes):
```bash
make calibrate CYCLE=1
make calibrate CYCLE=1 ARGS="--max_passes 8 --anchor_passes 1,2,4,8 --openings 30"
```

### Demo

**Open the page that shows how the agent picks a move** (in the browser, at `localhost:8501`):
```bash
make demo
GOMOKU_DEMO_MODELS=/path/to/models make demo   # checkpoints somewhere else
```

### Code Quality

**Check linting**:
```bash
make lint
```

**Auto-fix linting issues**:
```bash
make lint-fix
```

**Format code**:
```bash
make format
```

**Clean checkpoints and logs**:
```bash
make clean
```

## Configuration

Every cycle uses `az_reference` (plain AlphaZero self-play) unless told otherwise.

You can override this by explicitly specifying `CONFIG`:
```bash
make train CYCLE=2 CONFIG=phaseC_c2  # Use an earlier config instead
```

Flags in `ARGS` must be fields of the selected config; an unknown flag stops the run.

## Examples

### Complete Cycle 2 Workflow

```bash
# 1. Run self-play
make self-play CYCLE=2

# 2. Analyze results
make analyze CYCLE=2

# 3. Train model
make train CYCLE=2

# 4. Evaluate in arena
make arena CANDIDATE_CYCLE=2 BASELINE_CYCLE=1
```

### Training with Custom Hyperparameters

```bash
make train CYCLE=2 ARGS="--learning_rate 0.0005 --batch_size 256 --epochs 15"
```

### Debugging

```bash
# Run all debug checks
make debug CYCLE=2

# Or run individual checks
uv run python debug/value_head_check.py --checkpoint checkpoints/models/c1_cycle2_last.pth --buffer checkpoints/buffers/replay_c1_cycle2.pkl
```

## Environment Variables

The Makefile sets `PYTHONPATH` automatically, so all Python commands work correctly.

## Troubleshooting

**Issue**: `ModuleNotFoundError: No module named 'utils.paths'`
- **Solution**: The Makefile sets PYTHONPATH automatically. If you run commands directly, use: `PYTHONPATH=. uv run python ...`

**Issue**: Config not found
- **Solution**: Make sure the config file exists in `configs/` directory. Check with: `ls configs/phaseC_c*.py`

**Issue**: Buffer not found
- **Solution**: Run self-play first: `make self-play CYCLE=2`

