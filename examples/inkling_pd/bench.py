"""Same-host 1P1D and colocated controls. Both endpoints are trusted local services."""

import argparse
import concurrent.futures
import json
import shutil
import time
import uuid
from pathlib import Path

import requests


def generate(endpoint, prompt, count, params, token_times, tokens, *, request_id=None):
    body = dict(
        model="inkling",
        prompt=prompt,
        max_tokens=count,
        ignore_eos=True,
        temperature=0,
        stream=True,
        return_token_ids=True,
        vllm_xargs=params,
    )
    if request_id is not None:
        body["request_id"] = request_id
    with requests.post(
        endpoint + "/v1/completions", json=body, stream=True, timeout=(10, 300)
    ) as response:
        if not response.ok:
            raise RuntimeError(response.text[:800])
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data: {"):
                continue
            item = json.loads(line[6:])
            if "error" in item:
                raise RuntimeError(item["error"])
            for token in item["choices"][0].get("token_ids") or ():
                tokens.append(token)
                token_times.append(time.monotonic())


def run_one(p, d, root, mode, prompt, count, row, *, backend="tmpfs", tp=2):
    tokens, times = [], []
    start = time.monotonic()
    transfer_size = 0
    transfers = {}
    handoff_gap = None
    source_group_pages = None
    if mode == "pd":
        ticket = uuid.uuid4().hex
        lease = root / ticket
        lease.mkdir(mode=0o700)
        params = {"rlt_pd_ticket": ticket}
        try:
            generate(p, prompt, 1, params, times, tokens)
            if len(tokens) != 1:
                raise RuntimeError(f"prefill produced {len(tokens)} tokens")
            shards = list(lease.glob("*.safetensors"))
            if backend == "tmpfs" and len(shards) != tp:
                raise RuntimeError(f"expected {tp} rank shards, got {len(shards)}")
            if backend == "nixl":
                receipts = list(lease.glob("sample-*"))
                if shards or len(receipts) != 1:
                    raise RuntimeError("expected a native NIXL receipt and zero staged shards")
                descriptor = json.loads(receipts[0].read_text())["transfer"]
                source_group_pages = [len(group) for group in descriptor["remote_block_ids"]]
                if descriptor["tp_size"] != tp or descriptor["remote_num_tokens"] != len(prompt):
                    raise RuntimeError("incorrect native producer descriptor")
            transfer_size = sum(f.stat().st_size for f in shards)
            if count > 1:
                generate(d, prompt + tokens[:1], count - 1, params, times, tokens)
                handoff_gap = times[1] - times[0]
            transfers = {f.stem: json.loads(f.read_text()) for f in lease.glob("*.json")}
        finally:
            shutil.rmtree(lease, ignore_errors=True)
    else:
        endpoint = d if mode == "dual" and row % 2 else p
        generate(endpoint, prompt, count, None, times, tokens)
        ticket = None
    if len(tokens) != count:
        raise RuntimeError(f"{mode}: received {len(tokens)} of {count}")
    return dict(
        tokens=tokens,
        ttft=times[0] - start,
        itl=[b - a for a, b in zip(times, times[1:])],
        tpot=(times[-1] - times[0]) / max(count - 1, 1),
        bytes_on_disk=transfer_size,
        first_p_to_first_d_s=handoff_gap,
        source_group_pages=source_group_pages,
        ticket=ticket,
        transfers=transfers,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["tmpfs", "nixl"], default="tmpfs")
    parser.add_argument("--tp", type=int, choices=[1, 2], default=1)
    parser.add_argument("--prefill", required=True)
    parser.add_argument("--decode", required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["128/128", "4096/128", "1024/512"])
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument(
        "--modes", nargs="+", choices=["pd", "single", "dual"], default=["single", "pd", "dual"]
    )
    args = parser.parse_args()
    for case in args.cases:
        length, count = map(int, case.split("/"))
        for c in args.concurrency:
            for mode in args.modes:
                prompts = [
                    [(i * 17 + j * 113) % 10000 + 100 for i in range(length)] for j in range(c)
                ]
                start = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(c) as pool:
                    jobs = [
                        pool.submit(
                            run_one,
                            args.prefill,
                            args.decode,
                            args.root,
                            mode,
                            ids,
                            count,
                            j,
                            backend=args.backend,
                            tp=args.tp,
                        )
                        for j, ids in enumerate(prompts)
                    ]
                    requests_out = [j.result() for j in jobs]
                result = dict(
                    mode=mode, case=case, c=c, wall=time.monotonic() - start, requests=requests_out
                )
                with args.output.open("a") as f:
                    print(json.dumps(result), file=f)
                print(mode, case, c, round(result["wall"], 3), flush=True)


if __name__ == "__main__":
    main()
