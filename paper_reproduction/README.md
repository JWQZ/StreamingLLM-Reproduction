# Added evaluator

This directory contains the evaluator added for the main StreamingLLM experiments.

`block_attention.py` implements block-wise attention evaluation with dense attention, a sliding window, attention sinks, and the sliding-window recomputation oracle. `evaluate.py` runs the PPL, ablation, and latency experiments. `run_paper.sh` is the main shell entry point.

Before running, edit the path variables at the top of `run_paper.sh`.

```bash
bash paper_reproduction/run_paper.sh
```

The main controls are `PAPER_STAGES`, `PAPER_BLOCK_SIZE`, `PAPER_PPL_BIN`, `PAPER_RECOMPUTE_BATCH`, `PAPER_WARMUP`, and `PAPER_REPETITIONS`.
