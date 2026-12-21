# StreamingLLM Reproduction

This repository contains the author implementation, added evaluator, experiment logs, and result files for reproducing the main results of:

> Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024.

Paper: <https://arxiv.org/abs/2309.17453>  
Repository: <https://github.com/JWQZ/StreamingLLM-Reproduction>  
Author implementation: <https://github.com/mit-han-lab/streaming-llm>

## Reproduced results

- Figure 1 for the first PG-19 book with Llama-2-13B
- Figure 3 for Llama-2-7B, MPT-7B, Falcon-7B, and Pythia-12B on 20K-token text
- Figure 10 for Llama-2-7B and Llama-2-13B latency and memory
- Table 1 for replacing the initial tokens
- Table 2 for the number of attention sinks
- Table 6 for cache-size ablations

The final run contains 63 measurement JSON files. Aggregated CSV files and rendered figures are under `outputs/paper_reproduction/rendered/`.

## Repository layout

```text
streaming_llm/               Author implementation of KV cache and position shifts
examples/                    Author examples and long-text evaluation entry point
paper_reproduction/          Added evaluator and shell entry point
outputs/paper_reproduction/ Measurements, logs, CSV files, and figures
environment_versions.txt     Main package versions
DATA_SOURCES.md              Dataset and model source records
AUTHOR_README.md             README from the author repository
```

Large model weights and the PG-19 JSONL copy are excluded from this repository.

## Environment and paths

The experiment requires a Python environment with the versions listed in `environment_versions.txt`.

Edit the path variables at the top of `paper_reproduction/run_paper.sh` before running.

```bash
bash paper_reproduction/run_paper.sh
```

The main controls are `PAPER_STAGES`, `PAPER_BLOCK_SIZE`, `PAPER_PPL_BIN`, `PAPER_RECOMPUTE_BATCH`, `PAPER_WARMUP`, and `PAPER_REPETITIONS`.

## Results

- `outputs/paper_reproduction/summary.json` contains all completed measurements
- `outputs/paper_reproduction/summary.csv` contains scalar summaries
- Each model/method combination has a separate JSON file with PPL curves and timing
- `outputs/paper_reproduction/rendered/figure_1.png`, `figure_3.png`, and `figure_10.png` match the structure of the paper figures
- `outputs/paper_reproduction/worker_*.log` contains sanitized experiment logs

The course report will be added under `report/` after the Markdown version is finalized.
