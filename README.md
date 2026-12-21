# StreamingLLM Reproduction

This repository contains the code, scripts, logs, and result files used to reproduce the main experiments of:

> Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. *Efficient Streaming Language Models with Attention Sinks*. ICLR 2024.

Paper: <https://arxiv.org/abs/2309.17453>  
Repository: <https://github.com/JWQZ/StreamingLLM-Reproduction>  
Official implementation: <https://github.com/mit-han-lab/streaming-llm>

## What the method does

A normal sliding-window cache keeps only the most recent key and value states. Once the first tokens leave the cache, perplexity can rise sharply. StreamingLLM keeps a small number of initial tokens as attention sinks and combines them with the recent tokens. For rotary-position models, the implementation also applies the position shift used by the paper so that the cached states are interpreted according to their positions inside the current cache.

## Reproduced experiments

The repository contains measurements for the following paper results.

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
paper_reproduction/          Added block evaluator and Hope worker script
outputs/paper_reproduction/ Final PG-19 measurements, logs, CSV files, and figures
environment_versions.txt     Main package versions in envs/streaming
DATA_SOURCES.md              Dataset and model source records
AUTHOR_README.md             README from the author repository
```

Large model weights and the PG-19 JSONL copy stay on codelab. They are not committed to GitHub.

## Environment

The experiments use the codelab environment at `/mnt/dolphinfs/hdd_pool/docker/user/hadoop-search/chenjinwen04/envs/streaming`.

The main versions are listed in [environment_versions.txt](environment_versions.txt).

## Running the Hope job

The Hope entry point is `paper_reproduction/paper.hope`. The worker uses absolute codelab paths for the environment, models, data, and output directory.

```bash
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-search/chenjinwen04/Gen_AI_project_2026/streaming-llm/paper_reproduction
hope run paper.hope
```

The worker stages the following phases in order.

1. Short numerical smoke tests for the four supported attention implementations
2. Figure 10 latency and memory measurements
3. Figure 1 and Figure 3 PPL measurements
4. Table 2 and Table 6 ablations
5. Sliding-window recomputation oracle measurements

`paper_reproduction/run_paper.sh` exposes the main controls through shell variables, including `PAPER_STAGES`, `PAPER_BLOCK_SIZE`, `PAPER_PPL_BIN`, `PAPER_RECOMPUTE_BATCH`, `PAPER_WARMUP`, and `PAPER_REPETITIONS`.

## Reading the results

- `outputs/paper_reproduction/summary.json` contains all completed measurements
- `outputs/paper_reproduction/summary.csv` contains scalar summaries
- Each model/method combination has a separate JSON file with the PPL curve and timing
- `outputs/paper_reproduction/rendered/figure_1.png`, `figure_3.png`, and `figure_10.png` match the structure of the paper figures
- `outputs/paper_reproduction/*worker-0.log` contains the Hope worker logs

## Reproduction report

The course report is being revised separately. It will be added under `report/` after the final Markdown version is ready.
