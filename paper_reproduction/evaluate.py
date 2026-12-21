"""Offline PG-19 reproduction for StreamingLLM arXiv:2309.17453v4."""

import argparse
import csv
import gc
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from block_attention import BlockAttention
from streaming_llm.enable_streaming_llm import enable_streaming_llm


FIG3 = {'Llama-2-7b-hf': 2048, 'MPT-7B': 1024, 'Falcon-7B': 1024, 'Pythia-12B': 1024}
LLAMAS = ('Llama-2-7b-hf', 'Llama-2-13b-hf')
EFFICIENCY_WINDOWS = (256, 512, 1024, 2048, 4096)


@dataclass(frozen=True)
class Case:
    model: str
    method: str
    window: int = 0
    sinks: int = 0
    limit: int = 0
    first_book: bool = False
    newline: bool = False
    references: tuple = ()

    @property
    def key(self):
        length = 'first-book' if self.first_book else str(self.limit)
        suffix = '-newline' if self.newline else ''
        return '{}-{}-{}-{}-{}{}'.format(self.model, self.method, self.window, self.sinks, length, suffix)


def paper_cases():
    for name, window in FIG3.items():
        yield Case(name, 'dense', limit=20000, references=('figure_3',))
        yield Case(name, 'window', window, limit=20000, references=('figure_3',))
        yield Case(name, 'streaming', window, 4, 20000, references=('figure_3',))
        ablation_window = window * 2
        for sinks in (0, 1, 2, 4, 8):
            references = ('table_2', 'table_6') if sinks == 4 else ('table_2',)
            yield Case(name, 'streaming' if sinks else 'window', ablation_window, sinks, 400000, references=references)
        for size in (ablation_window // 8, ablation_window // 4, ablation_window // 2):
            yield Case(name, 'streaming', size, 4, 400000, references=('table_6',))
    name = LLAMAS[1]
    yield Case(name, 'dense', first_book=True, references=('figure_1',))
    yield Case(name, 'window', 1024, first_book=True, references=('figure_1', 'table_1'))
    yield Case(name, 'streaming', 1024, 4, first_book=True, references=('figure_1', 'table_1'))
    yield Case(name, 'streaming', 1024, 4, first_book=True, newline=True, references=('table_1',))


def oracle_cases():
    for name, window in FIG3.items():
        yield Case(name, 'recompute', window, limit=20000, references=('figure_3',))
    yield Case(LLAMAS[1], 'recompute', 1024, first_book=True, references=('figure_1',))


def load_model(root, name, dtype=torch.bfloat16):
    path = root / name
    if not (path / '.verified').is_file():
        raise FileNotFoundError('Verified model not found: {}'.format(path))
    print('Loading {}'.format(path), flush=True)
    model, load_info = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, low_cpu_mem_usage=True, device_map={'': 0},
        local_files_only=True, trust_remote_code=False, output_loading_info=True,
    )
    missing = set(load_info['missing_keys']) & set(dict(model.named_parameters()))
    if missing or load_info['mismatched_keys']:
        raise RuntimeError('Missing or mismatched weights: {} {}'.format(missing, load_info['mismatched_keys']))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model.eval()
    return model, tokenizer


def read_tokens(path, tokenizer, limit, first_book=False):
    documents = []
    count = 0
    with path.open(encoding='utf-8') as dataset:
        for line in dataset:
            row = json.loads(line)
            ids = tokenizer(row['text'], add_special_tokens=True, verbose=False, return_tensors='pt').input_ids[0]
            documents.append(ids)
            count += ids.numel()
            if first_book or count >= limit + 1:
                break
    tokens = torch.cat(documents)
    if not first_book and tokens.numel() < limit + 1:
        raise RuntimeError('PG-19 has fewer than {} requested predictions'.format(limit))
    return tokens if first_book else tokens[:limit + 1]


def nll(model, hidden, labels):
    logits = model.get_output_embeddings()(hidden).float()
    return F.cross_entropy(logits.flatten(0, -2), labels.flatten(), reduction='none')


class SampledLoss:
    def __init__(self, bins):
        self.bins = bins
        self.sums = []
        self.count = 0
        self.pending = []

    def add(self, values):
        for index, value in enumerate(values):
            if not math.isfinite(value):
                raise FloatingPointError('Non-finite next-token loss at prediction {}'.format(self.count + index + 1))
        self.pending.extend(float(value) for value in values)
        self.count += len(values)
        while len(self.pending) >= self.bins:
            self.sums.append((sum(self.pending[:self.bins]), self.bins))
            del self.pending[:self.bins]

    def finish(self):
        if self.pending:
            self.sums.append((sum(self.pending), len(self.pending)))
            self.pending.clear()
        position = 0
        curve = []
        for total, count in self.sums:
            position += count
            curve.append({'token': position, 'nll': total / count, 'ppl': math.exp(total / count)})
        loss = sum(total for total, _ in self.sums) / self.count
        return {'ppl': math.exp(loss), 'mean_nll': loss, 'tokens': self.count, 'curve': curve}


def rolling(model, tokens, case, args):
    ctrl = BlockAttention(model, case.window or None, case.sinks)
    accumulator = SampledLoss(args.ppl_bin)
    offsets = range(0, tokens.numel() - 1, args.block_size)
    started = time.monotonic()
    last_report = started
    with ctrl.install():
        for offset in offsets:
            end = min(tokens.numel() - 1, offset + args.block_size)
            hidden = ctrl.hidden(tokens[offset:end][None, :])
            values = nll(model, hidden, tokens[None, offset + 1:end + 1])
            accumulator.add(values.cpu().tolist())
            if time.monotonic() - last_report >= 30:
                print('  {} / {} tokens'.format(end, tokens.numel() - 1), flush=True)
                last_report = time.monotonic()
    result = accumulator.finish()
    result['seconds'] = time.monotonic() - started
    return result


def atomic_json(path, payload):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def recompute(model, tokens, case, args, output_dir):
    ctrl = BlockAttention(model, fresh=True)
    accumulator = SampledLoss(args.ppl_bin)
    count = tokens.numel() - 1
    window = min(case.window, count)
    checkpoint = output_dir / (case.key + '.progress')
    if checkpoint.exists():
        partial = json.loads(checkpoint.read_text(encoding='utf-8'))
        if partial['bins'] == args.ppl_bin and partial['sample_count'] == count:
            accumulator.sums = partial['sums']
            accumulator.pending = partial['pending']
            accumulator.count = partial['count']
    started = time.monotonic()
    last_report = started
    with ctrl.install():
        if accumulator.count == 0:
            # Every prediction before the first slide is a causal prefix of this same window.
            hidden = ctrl.hidden(tokens[:window][None, :])
            accumulator.add(nll(model, hidden, tokens[1:window + 1][None, :]).cpu().tolist())
        windows = tokens[:-1].unfold(0, window, 1)
        for offset in range(accumulator.count, count, args.recompute_batch):
            end = min(count, offset + args.recompute_batch)
            batch = windows[offset - window + 1:end - window + 1].contiguous()
            hidden = ctrl.hidden(batch)[:, -1, :]
            accumulator.add(nll(model, hidden, tokens[offset + 1:end + 1]).cpu().tolist())
            if time.monotonic() - last_report >= 60:
                atomic_json(checkpoint, {'bins': args.ppl_bin, 'sample_count': count, 'sums': accumulator.sums,
                                         'pending': accumulator.pending, 'count': accumulator.count})
                print('  {} / {} recomputed predictions'.format(end, count), flush=True)
                last_report = time.monotonic()
    result = accumulator.finish()
    result['seconds_this_attempt'] = time.monotonic() - started
    return result


def collect(output_dir):
    records = []
    for path in sorted(output_dir.glob('*.json')):
        if path.name == 'summary.json':
            continue
        data = json.loads(path.read_text(encoding='utf-8'))
        records.append({key: value for key, value in data.items() if key != 'curve'})
    atomic_json(output_dir / 'summary.json', records)
    fields = sorted({key for record in records for key in record})
    with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=fields)
        csv_writer.writeheader()
        csv_writer.writerows(records)


def execute_case(model, tokens, case, args):
    path = args.output / (case.key + '.json')
    if path.exists():
        print('Reuse {}'.format(case.key), flush=True)
        return
    print('Evaluating {}'.format(case.key), flush=True)
    info = dict(vars(case), gpu=torch.cuda.get_device_name(),
                precision=str(next(model.parameters()).dtype).split('.')[-1], status='ok')
    try:
        if case.method == 'recompute':
            result = recompute(model, tokens, case, args, args.output)
        else:
            result = rolling(model, tokens, case, args)
    except torch.cuda.OutOfMemoryError:
        if case.method != 'dense':
            raise
        info['status'] = 'oom'
        print('Dense attention ran out of GPU memory for {}'.format(case.key), flush=True)
    else:
        info.update(result)
    atomic_json(path, info)
    (args.output / (case.key + '.progress')).unlink(missing_ok=True)
    collect(args.output)
    gc.collect()
    torch.cuda.empty_cache()


def run_cases(cases, args):
    for name in dict.fromkeys(case.model for case in cases):
        model_cases = [case for case in cases if case.model == name and not (args.output / (case.key + '.json')).exists()]
        if not model_cases:
            continue
        model, tokenizer = load_model(args.models, name)
        tensors = {}
        for case in model_cases:
            kind = case.first_book
            if kind not in tensors:
                max_tokens = max(c.limit for c in model_cases if c.first_book == kind)
                tensors[kind] = read_tokens(args.data, tokenizer, max_tokens, kind).cuda()
            tokens = tensors[kind] if kind else tensors[kind][:case.limit + 1]
            if case.newline:
                tokens = tokens.clone()
                # Llama's SentencePiece may prepend a whitespace piece to a newline encoded in isolation.
                newline_ids = tokenizer.encode('\n', add_special_tokens=False)
                tokens[:case.sinks] = newline_ids[-1]
            execute_case(model, tokens, case, args)
        del model, tokenizer, tensors, tokens
        gc.collect()
        torch.cuda.empty_cache()


def measure(step, warmup, repetitions):
    for i in range(warmup):
        step(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for i in range(warmup, warmup + repetitions):
        step(i)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {'latency_ms': 1000 * elapsed / repetitions,
            'peak_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
            'peak_reserved_gb': torch.cuda.max_memory_reserved() / 1e9}


def run_efficiency(args):
    for name in LLAMAS:
        required = [args.output / 'figure_10-{}-{}.json'.format(name, window) for window in EFFICIENCY_WINDOWS]
        if all(path.exists() for path in required):
            continue
        model, tokenizer = load_model(args.models, name, dtype=torch.float16)
        lengths = max(EFFICIENCY_WINDOWS) + args.warmup + args.repetitions
        tokens = read_tokens(args.data, tokenizer, lengths).cuda()
        attention_layers = [(layer.self_attn, layer.self_attn.forward) for layer in model.model.layers]
        for window, path in zip(EFFICIENCY_WINDOWS, required):
            if path.exists():
                continue
            print('Benchmark {} / {}'.format(name, window), flush=True)
            def recomputation(index):
                ids = tokens[index + 1:index + window + 1][None, :]
                model(input_ids=ids, use_cache=False)
            torch.cuda.empty_cache()
            recomputed = measure(recomputation, args.warmup, args.repetitions)
            torch.cuda.empty_cache()
            cache = enable_streaming_llm(model, 4, window - 4)
            try:
                past = model(input_ids=tokens[:window][None, :], use_cache=True).past_key_values
                def streaming(index):
                    nonlocal past
                    ids = tokens[window + index:window + index + 1][None, :]
                    past = cache(model(input_ids=ids, past_key_values=past, use_cache=True).past_key_values)
                streamed = measure(streaming, args.warmup, args.repetitions)
                del past
            finally:
                for layer, original in attention_layers:
                    layer.forward = original
            atomic_json(path, {'references': ['figure_10'], 'model': name, 'window': window,
                               'gpu': torch.cuda.get_device_name(), 'precision': 'fp16',
                               'warmup': args.warmup, 'steps': args.repetitions,
                               'recompute': recomputed, 'streaming': streamed,
                               'speedup': recomputed['latency_ms'] / streamed['latency_ms'], 'status': 'ok'})
            collect(args.output)
        del model, tokenizer, tokens, attention_layers
        gc.collect()
        torch.cuda.empty_cache()


def smoke(args):
    for name in (*FIG3, LLAMAS[1]):
        model, tokenizer = load_model(args.models, name)
        tokens = read_tokens(args.data, tokenizer, 97).cuda()
        outcomes = {}
        for method in ('dense', 'streaming', 'recompute'):
            case = Case(name, method, 32 if method != 'dense' else 0, 4 if method == 'streaming' else 0, 97)
            if method == 'recompute':
                result = recompute(model, tokens, case, args, args.output)
            else:
                result = rolling(model, tokens, case, args)
            if result['tokens'] != 97 or not math.isfinite(result['ppl']):
                raise RuntimeError('Invalid smoke result: {} {}'.format(case, result))
            outcomes[method] = result['ppl']
        print('Smoke test {}: {}'.format(name, outcomes), flush=True)
        del model, tokenizer, tokens
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('smoke', 'figures', 'ablations', 'efficiency', 'oracle'), required=True)
    parser.add_argument('--block-size', type=int, required=True)
    parser.add_argument('--ppl-bin', type=int, required=True)
    parser.add_argument('--recompute-batch', type=int, required=True)
    parser.add_argument('--warmup', type=int, required=True)
    parser.add_argument('--repetitions', type=int, required=True)
    args = parser.parse_args()
    if min(args.block_size, args.ppl_bin, args.recompute_batch, args.repetitions) < 1 or args.warmup < 0:
        parser.error('Block size, bin width, batch size and repetitions must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    print('Stage: {} / torch {} / GPU {}'.format(args.stage, torch.__version__, torch.cuda.get_device_name()), flush=True)
    torch.manual_seed(0)
    with torch.inference_mode():
        if args.stage == 'smoke':
            smoke(args)
        elif args.stage == 'figures':
            run_cases([case for case in paper_cases() if any(ref in case.references for ref in ('figure_1', 'figure_3', 'table_1'))], args)
        elif args.stage == 'ablations':
            run_cases([case for case in paper_cases() if any(ref in case.references for ref in ('table_2', 'table_6'))], args)
        elif args.stage == 'oracle':
            run_cases(list(oracle_cases()), args)
        else:
            run_efficiency(args)


if __name__ == '__main__':
    main()
