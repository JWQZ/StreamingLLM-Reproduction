# StreamingLLM PG-19 复现

对应 [ICLR 2024 论文](https://arxiv.org/pdf/2309.17453v4)的图 1、3、10 和表 1、2、6。在本目录提交 `hope run paper.hope`。`run_paper.sh` 使用 `envs/streaming`、本地 ModelScope 权重和 PG-19 test JSONL，结果位于项目的 `outputs/paper_reproduction`。

- `efficiency` 用 Hugging Face 4.33 的逐 token 实现测延迟和显存。默认预热 5 步并测 32 步，实际 GPU 卡型写入结果。显存记录 PyTorch 峰值 allocated 和 reserved 字节数的十进制 GB。
- `figures` 和 `ablations` 按论文的窗口和样本长度逐 token 评分。每次以 128 个连续查询推进缓存，对近期 token 使用等价的 RoPE 相对偏移，对初始 token 使用压缩后的缓存位置。缓存容量以当前 token 之前的 KV 数计。PPL 曲线默认每 256 个预测汇总一次。
- `oracle` 为每个预测从头前向最近一整窗，窗口批处理用于减少运行开销。它保留已完成的预测区间，可以从检查点续跑。`PAPER_RECOMPUTE_BATCH`、`PAPER_BLOCK_SIZE`、`PAPER_PPL_BIN` 等参数由 shell 设置。
- `PAPER_STAGES` 可从 `smoke efficiency figures ablations oracle` 中选择阶段。各组合有单独的 JSON 输出，历史完整结果可以复用。修改实验口径时先使用独立输出目录。

图 5 的 4M-token 规模实验、流式问答和训练实验使用另外的模型、数据及训练配方。
