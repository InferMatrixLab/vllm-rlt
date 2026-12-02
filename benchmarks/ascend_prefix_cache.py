"""Time a fixed cohort on one NPU with or without a prepared shared prefix."""

import argparse
import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from vllm_rlt import CacheConfig, ExecutionConfig, SamplingParams, SchedulerConfig
from vllm_rlt.device import resolve_device
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.models import OuroForCausalLM
from vllm_rlt.request import RequestPhase


@dataclass(frozen=True)
class Workload:
    length: int
    outputs: int
    prefix: int
    clients: int
    blocks: int
    step_budget: int
    warm_clients: int


CASES = {
    "W1": Workload(128, 128, 96, 1, 128, 128, 1),
    "W2": Workload(128, 128, 96, 32, 2112, 4096, 32),
    "W3": Workload(4096, 128, 3072, 1, 2112, 256, 1),
    "W4": Workload(4096, 128, 3072, 32, 5280, 1024, 4),
    "W5": Workload(1024, 512, 768, 8, 3456, 2048, 8),
}


def inputs(work, seed, vocab):
    if vocab <= work.clients + 2:
        raise ValueError("checkpoint vocabulary is too small for the distinct request markers")
    # Preserve the donor and target token streams used in the fixed-cohort acceptance run.
    rng = random.Random(f"ascend-pr1/{seed}/W/{work.length}")
    prefix = rng.choices(range(vocab), k=work.prefix)
    marker = rng.randrange(vocab)
    prompts = [
        prefix + [(marker + i) % vocab] + rng.choices(range(vocab), k=work.length - work.prefix - 1)
        for i in range(-1, work.clients)
    ]
    return prompts[0], prompts[1:]


def cohort(engine, prompts, output_length, tag):
    params = SamplingParams(
        max_tokens=output_length,
        temperature=0,
        min_loops=4,
        max_loops=4,
        exit_threshold=1.0,
        ignore_eos=True,
    )
    cache = engine.cache_manager
    before = cache.prefix_hits
    strategy = cache.attention.packed_pool_prefill
    before_fia = strategy.calls if strategy else 0
    ids = [f"{tag}-{i}" for i in range(len(prompts))]
    submitted, first, completed, tokens, starts = {}, {}, {}, {}, {}
    rows = resident_peak = 0
    engine.model_runner.synchronize()
    start = perf_counter()
    for rid, prompt in zip(ids, prompts, strict=True):
        submitted[rid] = perf_counter()
        engine.add_request(rid, prompt, params)
    while engine.has_unfinished_requests():
        outputs = engine.step()
        now = perf_counter()
        resident_peak = max(resident_peak, len(cache._allocations))
        schedule = engine.last_schedule
        if schedule and schedule.phase == RequestPhase.PREFILL:
            for item in schedule.requests:
                starts.setdefault(item.request.request_id, item.token_start)
                rows += item.token_count
        for out in outputs:
            if out.token_ids:
                first.setdefault(out.request_id, now)
            if out.finished:
                if (
                    len(out.token_ids) != output_length
                    or out.exit_depths != [4] * output_length
                    or out.finish_reason != "length"
                ):
                    raise RuntimeError(f"unexpected completion for request {out.request_id}")
                tokens[out.request_id] = out.token_ids
                completed[out.request_id] = now
    engine.model_runner.synchronize()
    wall = perf_counter() - start
    hits = [starts[rid] for rid in ids]
    if (
        set(tokens) != set(ids)
        or cache.num_used_blocks
        or sum(hits) != cache.prefix_hits - before
        or rows + sum(hits) != sum(map(len, prompts))
    ):
        raise RuntimeError("incomplete cohort or inconsistent KV accounting")
    ttft = median((first[rid] - submitted[rid]) * 1000 for rid in ids)
    tpot = None
    if output_length > 1:
        tpot = median((completed[rid] - first[rid]) * 1000 / (output_length - 1) for rid in ids)
    return dict(
        wall_s=wall,
        ttft_p50_ms=ttft,
        tpot_p50_ms=tpot,
        e2e_p50_ms=median((completed[rid] - submitted[rid]) * 1000 for rid in ids),
        hits=hits,
        prefill_rows=rows,
        fia_calls=strategy.calls - before_fia if strategy else 0,
        resident_peak=resident_peak,
        token_ids=[tokens[rid] for rid in ids],
    )


def measure(engine, work, seed, vocab, primed):
    donor, targets = inputs(work, seed, vocab)
    warm_donor, warm_targets = inputs(work, ~seed, vocab)
    cohort(engine, [warm_donor], 1, "warm-donor")
    cohort(engine, warm_targets[: work.warm_clients], work.outputs, "warm")
    cache = engine.cache_manager
    cache.poll_prefixes()
    while cache._prefixes:
        cache._drop_refs(cache._evict_prefix())
    if cache._pending_prefixes or len(cache._free_blocks) != cache.num_blocks:
        raise RuntimeError("warmup did not return the full physical pool")
    primer_s = 0.0
    if primed:
        primer = cohort(engine, [donor[: work.prefix]], 1, "primer")
        if primer["hits"] != [0]:
            raise RuntimeError("primer unexpectedly reused cached pages")
        primer_s = primer["wall_s"]
    row = cohort(engine, targets, work.outputs, "target")
    if row["hits"] != [work.prefix if primed else 0] * work.clients:
        raise RuntimeError(f"unexpected target hits: {row['hits']}")
    count = work.clients * work.outputs
    return dict(
        **row,
        input_sha256=hashlib.sha256(
            json.dumps(targets, separators=(",", ":")).encode()
        ).hexdigest(),
        primer_s=primer_s,
        output_tok_s=count / row["wall_s"],
        inclusive_output_tok_s=count / (row["wall_s"] + primer_s),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, default="W4")
    parser.add_argument("--arm", choices=("off", "primed"), required=True)
    parser.add_argument("--seed", type=int, default=797543261)
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    args = parser.parse_args()
    if args.output.exists() or not args.checkpoint.is_dir():
        parser.error("supply a local checkpoint directory and a new output path")
    device = resolve_device("npu:0")
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    model = OuroForCausalLM.from_pretrained(
        args.checkpoint, device=device, dtype=torch.bfloat16
    ).eval()
    w = CASES[args.case]
    primed = args.arm == "primed"
    engine = StageEngine(
        model,
        attention_backend="ascend_eager",
        cache_config=CacheConfig(block_size=16, num_blocks=w.blocks, enable_prefix_caching=primed),
        execution_config=ExecutionConfig(
            packed_prefill=True, multi_stream=False, use_uva=False, ascend_paged_prefill=True
        ),
        scheduler_config=SchedulerConfig(
            max_num_seqs=w.clients, max_num_batched_tokens=w.step_budget, prefill_chunk_size=256
        ),
    )
    try:
        result = measure(engine, w, args.seed, model.config.vocab_size, primed)
    finally:
        engine.close()
    result.update(
        case=args.case,
        arm=args.arm,
        seed=args.seed,
        workload=asdict(w),
        checkpoint=str(args.checkpoint.resolve()),
        card=torch.npu.get_device_name(0),
        visible_devices=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
