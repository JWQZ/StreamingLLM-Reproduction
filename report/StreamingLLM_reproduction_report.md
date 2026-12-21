# StreamingLLM: Attention Sinks for Efficient Long-Sequence Streaming

> Course project reproduction report for Generative AI and Large Language Models
>
> Name: Chen Jinwen  
> Student ID: BY2642203  
> Repository: <https://github.com/JWQZ/StreamingLLM-Reproduction>

## 1. Paper and Reproduction Objective

The paper **Efficient Streaming Language Models with Attention Sinks** [1] studies inference for language models under continuous input. Dense attention keeps accumulating historical key and value states. Sliding-window attention limits the cache size, but it discards the key and value states of the earliest tokens as the window moves. The authors observe that many attention heads continue to assign high attention to a few tokens at the beginning of the sequence. These positions are called **attention sinks**.

StreamingLLM keeps a small number of initial key and value states together with the most recent states. It also recomputes positional information according to the positions inside the current cache. Intermediate history is discarded, while the cache size remains fixed, allowing the model to continue processing a long input stream.

This reproduction covers six groups of results from the paper.

- Figure 1, comparing dense attention, window attention, sliding-window recomputation, and StreamingLLM on the first PG-19 book with Llama-2-13B
- Figure 3, comparing PPL curves across four models on 20K-token text
- Figure 10, comparing per-token latency and memory for Llama-2-7B and Llama-2-13B
- Table 1, replacing the initial tokens
- Table 2, ablating the number of initial attention sinks
- Table 6, ablating the cache size

The reproduction tests three claims. Window attention degrades after the initial tokens leave the cache. Keeping four initial tokens restores stable long-text prediction. StreamingLLM grows more slowly in inference cost as the cache size increases.

## 2. Experimental Setup

### 2.1 Data

The experiments use the 100 books in the PG-19 test split. The data is stored as JSONL, with one book per line. Figure 3 uses the first 20,000 tokens. Table 1 uses 65,133 prediction positions from the first book. Tables 2 and 6 use the first 400,000 prediction positions from the concatenated text.

PG-19 is a public benchmark for long-range language modeling. Its original data description and test split are provided in [2].

### 2.2 Models

| Model | Parameters | Model source |
|---|---:|---|
| Llama-2-7B | 7B | [3], [8] |
| Llama-2-13B | 13B | [3], [9] |
| MPT-7B | 7B | [4], [10] |
| Falcon-7B | 7B | [5], [11] |
| Pythia-12B | 12B | [6], [12] |

### 2.3 Metrics and Parameters

Language-modeling results use token-level negative log-likelihood to compute perplexity.

$$
\mathrm{PPL}=\exp\left(-\frac{1}{N}\sum_{t=1}^{N}\log p(x_t\mid x_{<t})\right)
$$

StreamingLLM keeps four initial tokens by default. Figure 3 uses a cache size of 2,048 for Llama-2 and 1,024 for MPT, Falcon, and Pythia. The efficiency experiments run on one NVIDIA A100-SXM4-80GB GPU. Long-text PPL uses BF16, while the efficiency experiments use FP16.

The evaluation code is based on the official StreamingLLM implementation [7]. The reproduction adds block-wise forward passes, a sliding-window recomputation oracle, per-token latency, peak memory tracking, and checkpoint-based resumption.

## 3. Results and Analysis

### 3.1 Figure 1: The First PG-19 Book

![Figure 1. PPL comparison on the first PG-19 book with Llama-2-13B](figure_1.png)

| Method | Reproduction PPL | Paper PPL |
|---|---:|---:|
| Dense attention | 5489.58 | 5641.00 |
| Window attention | 5466.61 | 5158.07 |
| Sliding-window recomputation | 5.42 | 5.43 |
| StreamingLLM | 5.40 | 5.40 |

Keeping four initial tokens reduces PPL from approximately 5,467 to 5.40 and brings the result close to the sliding-window recomputation baseline. This reproduces the main conclusion of the paper for this experiment.

### 3.2 Figure 3: Long Text with 20K Tokens

![Figure 3. PPL curves on 20K-token text](figure_3.png)

All four models show the overall trend reported in the paper. Dense attention degrades after the input exceeds the training window. Window attention degrades after cached tokens are evicted. StreamingLLM remains close to the sliding-window recomputation curve.

| Model | Dense | Window | Recompute | StreamingLLM |
|---|---:|---:|---:|---:|
| Llama-2-7B | 1873.82 | 2798.96 | 5.58 | 5.59 |
| MPT-7B | 393.89 | 781.21 | 7.83 | 8.57 |
| Falcon-7B | 359.62 | 11.43 | 7.76 | 7.75 |
| Pythia-12B | 463.72 | 16.17 | 8.09 | 8.79 |

Window attention on Pythia-12B does not show the same magnitude of PPL explosion as Llama-2 or MPT at 20K tokens. StreamingLLM still remains close to the recomputation baseline. Differences in absolute values may come from checkpoint versions, the Transformers version, positional handling, and model-source differences.

### 3.3 Tables 1 and 2: Attention-Sink Ablations

Table 1 uses Llama-2-13B on the first PG-19 book.

| Configuration | PPL |
|---|---:|
| Window attention, 0+1024 | 5466.61 |
| StreamingLLM, 4+1020 | 5.40 |
| StreamingLLM with four newline tokens | 5.50 |

Four initial tokens are generally sufficient to recover stable performance in Table 2.

| Model | 0 sinks | 1 sink | 2 sinks | 4 sinks | 8 sinks |
|---|---:|---:|---:|---:|---:|
| Llama-2-7B | 3361.63 | 12.73 | 12.68 | 9.61 | 9.56 |
| MPT-7B | 444.68 | 15.04 | 15.05 | 15.04 | 15.03 |
| Falcon-7B | 17.91 | 12.12 | 12.12 | 12.12 | 12.12 |
| Pythia-12B | 22.58 | 13.80 | 14.11 | 14.11 | 13.95 |

### 3.4 Table 6: Cache-Size Ablation

Table 6 keeps four initial tokens fixed and changes the number of recent tokens. Values in parentheses are the corresponding values from the paper.

| Model | 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|
| MPT-7B | 14.36 (14.12) | 14.16 (14.25) | 14.29 (14.33) | 15.04 (14.99) |
| Falcon-7B | 13.60 (13.61) | 12.84 (12.84) | 12.34 (12.34) | 12.12 (12.84) |
| Pythia-12B | 14.55 (13.17) | 13.96 (12.52) | 13.59 (12.08) | 14.11 (12.09) |

Llama-2 uses the cache sizes specified separately in the paper.

| Model | 512 | 1024 | 2048 | 4096 |
|---|---:|---:|---:|---:|
| Llama-2-7B | 9.74 (9.73) | 9.32 (9.32) | 9.09 (9.08) | 9.61 (9.59) |

A larger cache does not guarantee a lower PPL. Llama-2-7B decreases from 9.74 to 9.09 and then rises to 9.61 at a cache size of 4,096. MPT, Falcon, and Pythia also show fluctuations. This agrees with the observation in the paper that the models do not always use the additional local context effectively.

### 3.5 Figure 10: Inference Efficiency

![Figure 10. Latency and memory for Llama-2-7B and Llama-2-13B](figure_10.png)

On one NVIDIA A100-SXM4-80GB GPU, the 4,096-token cache gives a sliding-window recomputation latency of 678.17 ms/token and a StreamingLLM latency of 43.88 ms/token for Llama-2-7B, corresponding to a 15.46x speedup. The corresponding speedup for Llama-2-13B is 16.01x.

As the cache grows, recomputation latency rises quickly, while StreamingLLM grows more slowly. The memory curves record PyTorch peak allocated memory, so their absolute values depend on the GPU, precision, and implementation version.

## 4. Conclusion and Limitations

The experiments support the three main conclusions of the paper.

1. Window attention degrades after the initial tokens are evicted.
2. A small number of initial tokens brings StreamingLLM close to the sliding-window recomputation baseline.
3. StreamingLLM keeps per-token inference latency low as the cache grows.

This report does not cover the paper's 4M-token full-scale curve, StreamEval, streaming ARC question answering, LongBench, or sink-token pretraining. The efficiency experiments use an A100 rather than the A6000 used in the paper, so the latency values should be interpreted as measurements in the reproduction environment.

## References

[1] XIAO G, TIAN Y, CHEN B, et al. Efficient Streaming Language Models with Attention Sinks[C]//International Conference on Learning Representations. 2024. https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html.

[2] RAE J W, POTAPENKO A, JAYAKUMAR S M, et al. Compressive Transformers for Long-Range Sequence Modelling[C]//International Conference on Learning Representations. 2020. https://openreview.net/forum?id=SylKikSYDH.

[3] TOUVRON H, MARTIN L, STONE K, et al. Llama 2: Open Foundation and Fine-Tuned Chat Models[R]. Meta Platforms, Inc., 2023. https://arxiv.org/abs/2307.09288.

[4] MOSAICML. Introducing MPT-7B: A New Standard for Open-Source, Commercially Usable LLMs[EB/OL]. Databricks Blog, 2023. https://www.mosaicml.com/blog/mpt-7b.

[5] PENEDO G, MALARTIC Q, HESSLOW D, et al. The RefinedWeb Dataset for Falcon LLM: Outperforming Curated Corpora with Web Data Only[C]//Advances in Neural Information Processing Systems. 2023, 36. https://proceedings.neurips.cc/paper_files/paper/2023/hash/fa3ed726cc5073b9c31e3e49a807789c-Abstract-Datasets_and_Benchmarks.html.

[6] BIDERMAN S, SCHOELKOPF H, ANTHONY Q, et al. Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling[C]//Proceedings of the 40th International Conference on Machine Learning. PMLR, 2023, 202:2397-2430. https://proceedings.mlr.press/v202/biderman23a.html.

[7] MIT-HAN-LAB. StreamingLLM: Efficient Streaming Language Models with Attention Sinks[EB/OL]. GitHub repository, 2023. https://github.com/mit-han-lab/streaming-llm.

[8] SHAKECHEN. Llama-2-7b-hf[DB/OL]. ModelScope model repository, 2023. https://modelscope.cn/models/shakechen/Llama-2-7b-hf.

[9] YDYAJYA. Llama-2-13b-hf[DB/OL]. ModelScope model repository, 2023. https://modelscope.cn/models/ydyajyA/Llama-2-13b-hf.

[10] MOSAICML. mpt-7b[DB/OL]. ModelScope model repository, 2023. https://modelscope.cn/models/mosaicml/mpt-7b.

[11] AI-MODELSCOPE. falcon-7b[DB/OL]. ModelScope model repository, 2023. https://modelscope.cn/models/AI-ModelScope/falcon-7b.

[12] ELEUTHERAI. pythia-12b[DB/OL]. ModelScope model repository, 2023. https://modelscope.cn/models/EleutherAI/pythia-12b.
