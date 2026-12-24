"""Replay identical requests on the private 1P1D and colocated endpoints."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
from proxy import DEFAULT_MODEL, generate


async def run_one(client, p, d, prompt, count, *, model=DEFAULT_MODEL):
    tokens, events = [], []
    start = time.monotonic()
    async for ids in generate(client, p, d, prompt, count, model=model):
        events.append((time.monotonic() - start, len(ids)))
        tokens.extend(ids)
    if len(tokens) != count:
        raise RuntimeError(f"received {len(tokens)} of {count} tokens")
    return dict(
        tokens=tokens,
        ttft=events[0][0],
        tpot=(events[-1][0] - events[0][0]) / max(count - 1, 1),
        events=events,
    )


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="served model name on both endpoints"
    )
    parser.add_argument("--prefill", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["128/128", "4096/128", "1024/512"])
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8])
    args = parser.parse_args()

    # P can be idle for a full decode. Retire pooled connections before
    # vLLM's five-second default without retrying a handoff.
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=2)
    async with httpx.AsyncClient(timeout=300, trust_env=False, limits=limits) as client:
        for case in args.cases:
            length, count = map(int, case.split("/"))
            for c in args.concurrency:
                prompts = [
                    [(i * 17 + j * 113) % 10000 + 100 for i in range(length)] for j in range(c)
                ]
                for mode, d in (("single", None), ("pd", args.decode)):
                    start = time.monotonic()
                    rows = await asyncio.gather(
                        *(
                            run_one(client, args.prefill, d, ids, count, model=args.model)
                            for ids in prompts
                        )
                    )
                    wall = time.monotonic() - start
                    result = dict(
                        model=args.model, mode=mode, case=case, c=c, wall=wall, requests=rows
                    )
                    with args.output.open("a") as f:
                        print(json.dumps(result), file=f)
                    print(mode, case, c, round(c * count / wall, 2), "output tok/s", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
