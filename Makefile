# Makefile for AlphaZero Project
# Run `make help` to see available commands

# --- Configuration ---
# Default cycle to run. Override from CLI: make train CYCLE=2
CYCLE ?= 1

# Default config file: the plain-AlphaZero reference config, for every cycle.
# Override from CLI: make train CYCLE=2 CONFIG=phaseC_c2
CONFIG ?= az_reference

# Default cycles for arena comparison. Override from CLI.
CANDIDATE_CYCLE ?= $(CYCLE)
BASELINE_CYCLE ?= $(shell expr $(CYCLE) - 1)

# Which checkpoint of a cycle gets evaluated: "last" (the default) is the one the next
# cycle's self-play continues from, so the arena measures the model that actually generates
# data. "best" is the lowest held-out value loss, kept for comparison: make arena CKPT=best
CKPT ?= last

# Paths derived from cycle numbers
CANDIDATE_MODEL := checkpoints/models/c1_cycle$(CANDIDATE_CYCLE)_$(CKPT).pth
BASELINE_MODEL := checkpoints/models/c1_cycle$(BASELINE_CYCLE)_$(CKPT).pth
CYCLE_MODEL := checkpoints/models/c1_cycle$(CYCLE)_$(CKPT).pth
CYCLE_BUFFER := checkpoints/buffers/replay_c1_cycle$(CYCLE).pkl
CYCLE_MODEL_LAST := checkpoints/models/c1_cycle$(CYCLE)_last.pth

# Previous cycle's model - the starting checkpoint this cycle trained from, needed by
# the held-out calibration check (it retrains fresh copies, so it needs the pre-training
# starting point, not this cycle's own already-trained model). No previous cycle for
# CYCLE=1 (starts from scratch); the debug target skips the check gracefully in that case.
PREV_CYCLE := $(shell expr $(CYCLE) - 1)
PREV_MODEL_LAST := checkpoints/models/c1_cycle$(PREV_CYCLE)_last.pth

# Pass-through arguments for training overrides
# Example: make train CYCLE=2 ARGS="--learning_rate 0.0005"
ARGS ?=

.PHONY: help lint lint-fix format format-all clean all \
        self-play train analyze debug arena anchors calibrate test demo

# Set PYTHONPATH to current directory (project root)
export PYTHONPATH := $(shell pwd)

# Show available commands
help:
	@echo "Available commands:"
	@echo ""
	@echo "  Self-Play & Training:"
	@echo "    make self-play [CYCLE=N] [CONFIG=az_reference]"
	@echo "    make train [CYCLE=N] [CONFIG=az_reference] [ARGS=\"--learning_rate 0.001\"]"
	@echo ""
	@echo "  Analysis & Evaluation:"
	@echo "    make analyze [CYCLE=N]"
	@echo "    make debug [CYCLE=N]"
	@echo "    make arena [CANDIDATE_CYCLE=N] [BASELINE_CYCLE=M]   # two cycles, 100 paired openings"
	@echo "    make anchors [CYCLE=N]                              # one cycle vs random / tactical / search"
	@echo "    make calibrate [CYCLE=N]                            # how many training passes this buffer supports"
	@echo ""
	@echo "  Demo:"
	@echo "    make demo           # Open the page that shows how the agent picks a move"
	@echo ""
	@echo "  Code Quality:"
	@echo "    make test           # Run the test suite, the demo page's included"
	@echo "    make lint           # Check code with ruff"
	@echo "    make lint-fix       # Auto-fix linting issues"
	@echo "    make format         # Format code with ruff"
	@echo "    make clean          # Clean checkpoints and logs"
	@echo ""
	@echo "Examples:"
	@echo "  make train CYCLE=2                    # Train cycle 2 with the reference config"
	@echo "  make train CYCLE=2 CONFIG=phaseC_c2    # Train cycle 2 with an explicit config"
	@echo "  make self-play CYCLE=2                 # Run self-play for cycle 2"
	@echo "  make analyze CYCLE=2                   # Analyze cycle 2 self-play data"

# --- Core Workflow ---
self-play:
	uv run python cli/self_play/self_play_main.py --cycle $(CYCLE) --config $(CONFIG) $(ARGS)

train:
	uv run python cli/train/train_loop_main.py --cycle $(CYCLE) --config $(CONFIG) $(ARGS)

analyze:
	PYTHONPATH=. uv run python cli/self_play/analyze_jsonl.py --cycle $(CYCLE)

debug:
	@echo "Running debug checks for CYCLE=$(CYCLE)"
	uv run python debug/value_head_check.py \
	  --checkpoint $(CYCLE_MODEL_LAST) \
	  --buffer $(CYCLE_BUFFER)
	uv run python debug/policy_head_check.py \
	  --checkpoint $(CYCLE_MODEL_LAST) \
	  --buffer $(CYCLE_BUFFER)
	uv run python debug/training_smoke_check.py \
	  --checkpoint $(CYCLE_MODEL_LAST) \
	  --buffer $(CYCLE_BUFFER)
	@if [ -f "$(PREV_MODEL_LAST)" ]; then \
	  echo "=== held-out calibration check ==="; \
	  uv run python scripts/diagnose_value_head_holdout.py --quick \
	    --buffer $(CYCLE_BUFFER) \
	    --init_checkpoint $(PREV_MODEL_LAST); \
	else \
	  echo "[debug] Skipping held-out calibration check: no previous-cycle checkpoint at $(PREV_MODEL_LAST)"; \
	fi

# Both targets start every pair of games from a different generated opening and play it
# once per colour, so the games are distinct without any evaluation-time noise.
arena:
	@echo "Comparing CANDIDATE=$(CANDIDATE_MODEL) vs BASELINE=$(BASELINE_MODEL)"
	PYTHONPATH=. uv run python scripts/arena.py \
	  --baseline $(BASELINE_MODEL) \
	  --candidate $(CANDIDATE_MODEL) \
	  --openings 100 --sims 400 --seed 42 \
	  --out checkpoints/arena/arena_c$(CANDIDATE_CYCLE)_vs_c$(BASELINE_CYCLE).json \
	  --cycle $(CANDIDATE_CYCLE) \
	  $(ARGS)

# A cycle's model against the fixed, checkpoint-free opponents. "search" is the same MCTS and
# budget with no network, so beating it is what shows the network is contributing anything.
anchors:
	@for anchor in random tactical search; do \
	  echo "=== CYCLE $(CYCLE) ($(CYCLE_MODEL)) vs $$anchor ==="; \
	  PYTHONPATH=. uv run python scripts/arena.py \
	    --baseline $$anchor \
	    --candidate $(CYCLE_MODEL) \
	    --openings 50 --sims 400 --seed 42 \
	    --out checkpoints/arena/arena_c$(CYCLE)_vs_$$anchor.json \
	    --cycle $(CYCLE) \
	    $(ARGS) || exit 1; \
	done

# Trains a throwaway model on a cycle's buffer for a long time, with early stopping off,
# recording held-out loss every half pass and the anchor score at 1, 2, 4, 8 and 16 passes.
# Starts from the previous cycle's weights when they exist, as real training would. Does not
# touch the cycle's own checkpoints.
calibrate:
	PYTHONPATH=. uv run python scripts/calibrate_training_length.py \
	  --buffer $(CYCLE_BUFFER) \
	  $(if $(wildcard $(PREV_MODEL_LAST)),--init_checkpoint $(PREV_MODEL_LAST),) \
	  --out checkpoints/calibration/c$(CYCLE)/training_length.json \
	  $(ARGS)

# The page that shows what the agent's choice is made of: the network's guess, the search,
# the expected line. Reads checkpoints from checkpoints/server_baseline_2026-11-21/models or
# checkpoints/models, else the three kept in demo/weights; point it elsewhere with
# GOMOKU_DEMO_MODELS=/path/to/models.
demo:
	uv run --group demo streamlit run demo/app.py

# The demo group is included so the page's own smoke test runs instead of being skipped.
test:
	uv run --group demo pytest

# --- Code Quality ---
lint:
	uv run ruff check .

lint-fix:
	uv run ruff check . --fix

format:
	uv run ruff format .

# --- Cleanup ---
clean:
	@echo "Cleaning checkpoints and logs..."
	@find checkpoints -type f ! -name ".gitkeep" -delete
	@find logs -type f ! -name ".gitkeep" -delete

all: lint-fix format
