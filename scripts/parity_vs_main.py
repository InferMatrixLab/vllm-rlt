#!/usr/bin/env python
"""Greedy parity harness: plugin engine vs vllm-rlt main engine.

Compares /v1/completions greedy outputs between the plugin2 branch server
(vLLM + vllm_rlt plugin) and a main-branch reference server
(vllm_rlt.entrypoints.serve). The main engine only accepts string prompts
and renders byte-level tokens raw (<0x0A>, U+2581 space markers), so its
text is normalized before comparison.

Covers: prompt lengths 16/120/512/1900 x max_tokens 1/8/64 (sequential),
a 3-round multi-turn conversation, and a 16-request mixed-length
concurrent wave. Reports per-case EXACT or token-level agreement prefix.

Cross-engine bf16 kernels differ (TRITON_ATTN vs main triton), so exact
match is expected everywhere except near-tie logits; the --self-noise mode
measures one engine's own sequential-vs-concurrent noise floor for
comparison.

Usage:
  python scripts/parity_vs_main.py --model ~/models/Nanbeige4.2-3B
      --plugin-url http://localhost:8001 --main-url http://localhost:8002
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE_SENTENCES = [
    "The history of computing is a story of abstraction layers. ",
    "机器学习系统通常包含数据采集、特征工程、模型训练和在线推理四个阶段。 ",
    "In a small town near the coast, the baker woke before dawn every day. ",
    "分布式推理框架需要解决调度、内存复用与内核效率之间的权衡问题。 ",
]

RUN_RE = re.compile(r"(?:<0x[0-9A-Fa-f]{2}>)+")
ONE_RE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def normalize(text: str) -> str:
    """Undo the main engine's raw byte-level token rendering."""

    def decode(match: re.Match) -> str:
        try:
            raw = bytes(int(x, 16) for x in ONE_RE.findall(match.group(0)))
            return raw.decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return match.group(0)

    return RUN_RE.sub(decode, text).replace(chr(0x2581), " ")


class Parity:
    def __init__(self, tokenizer):
        self.tok = tokenizer

    def make_prompt(self, target_tokens: int, seed: int) -> str:
        rng = random.Random(seed)
        parts: list[str] = []
        n = 0
        while n < target_tokens:
            s = rng.choice(BASE_SENTENCES)
            parts.append(s)
            n += len(self.tok.encode(s))
        return "".join(parts)

    def gen(self, url: str, prompt: str, max_tokens: int) -> tuple[str, int, str]:
        payload = {
            "model": "nanbeige",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        req = urllib.request.Request(
            f"{url}/v1/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=900) as r:
            body = json.load(r)
        choice = body["choices"][0]
        usage = body.get("usage") or {}
        return choice["text"], usage.get("completion_tokens"), choice.get("finish_reason")

    def agreement(self, a: str, b: str) -> int:
        ia, ib = self.tok.encode(a), self.tok.encode(b)
        k = 0
        while k < min(len(ia), len(ib)) and ia[k] == ib[k]:
            k += 1
        return k

    def compare(self, pa, pb, label: str) -> bool:
        ta, tb = normalize(pa[0]), normalize(pb[0])
        if ta == tb:
            print(f"  {label}: EXACT (n={pa[1]}/{pb[1]}, finish={pa[2]}/{pb[2]})")
            return True
        k = self.agreement(ta, tb)
        n = min(len(self.tok.encode(ta)), len(self.tok.encode(tb)))
        print(f"  {label}: DIFF agree={k}/{n} n={pa[1]}/{pb[1]} finish={pa[2]}/{pb[2]}")
        return False

    def sequential_grid(self, plugin: str, main: str) -> tuple[int, int]:
        print("=== SEQUENTIAL GRID ===")
        exact = total = 0
        for length in (16, 120, 512, 1900):
            for max_tokens in (1, 8, 64) if length in (16, 120) else (64,):
                prompt = self.make_prompt(length, 4000 + length)
                pa = self.gen(plugin, prompt, max_tokens)
                pb = self.gen(main, prompt, max_tokens)
                print(
                    f"case len={length} max_tokens={max_tokens} "
                    f"prompt_toks={len(self.tok.encode(prompt))}"
                )
                exact += self.compare(pa, pb, "result")
                total += 1
        print(f"SEQUENTIAL: {exact}/{total} exact")
        return exact, total

    def multi_turn(self, plugin: str, main: str, rounds: int = 3) -> None:
        print("=== MULTI-TURN ===")
        ctx_plugin = ctx_main = self.make_prompt(120, 7000)
        for rnd in range(rounds):
            pa = self.gen(plugin, ctx_plugin, 32)
            pb = self.gen(main, ctx_main, 32)
            self.compare(pa, pb, f"round{rnd}")
            ctx_plugin += pa[0]
            ctx_main += pb[0]

    def concurrent(self, plugin: str, main: str) -> tuple[int, int]:
        print("=== CONCURRENT c16 (mixed lengths) ===")
        lengths = [16] * 4 + [120] * 6 + [512] * 4 + [1900] * 2
        mix = [self.make_prompt(L, 8000 + i) for i, L in enumerate(lengths)]
        results: dict[str, list] = {}
        for url, name in ((plugin, "plugin"), (main, "main")):
            t0 = time.time()
            with ThreadPoolExecutor(max_workers=16) as ex:
                results[name] = list(ex.map(lambda p: self.gen(url, p, 64), mix))
            print(f"{name} done in {time.time() - t0:.1f}s")
        ok = sum(
            self.compare(results["plugin"][i], results["main"][i], f"req{i}")
            for i in range(len(mix))
        )
        print(f"CONCURRENT: {ok}/{len(mix)} exact")
        return ok, len(mix)

    def self_noise(self, url: str) -> None:
        """Measure one engine's own seq-vs-concurrent noise floor."""
        print(f"=== SELF-NOISE {url} ===")
        lengths = [512, 1000, 1900, 1900, 512, 1000, 1900, 512]
        mix = [self.make_prompt(L, 7500 + i) for i, L in enumerate(lengths)]
        seq = [self.gen(url, p, 64) for p in mix]
        with ThreadPoolExecutor(max_workers=8) as ex:
            conc = list(ex.map(lambda p: self.gen(url, p, 64), mix))
        ok = sum(self.compare(seq[i], conc[i], f"req{i}") for i in range(len(mix)))
        print(f"SELF-NOISE: {ok}/{len(mix)} seq==conc")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plugin-url", default="http://localhost:8001")
    parser.add_argument("--main-url", default="http://localhost:8002")
    parser.add_argument("--model", required=True, help="model path for the tokenizer")
    parser.add_argument(
        "--self-noise",
        action="store_true",
        help="only measure the plugin engine seq-vs-conc noise floor",
    )
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    parity = Parity(tok)

    if args.self_noise:
        parity.self_noise(args.plugin_url)
        return
    parity.sequential_grid(args.plugin_url, args.main_url)
    parity.multi_turn(args.plugin_url, args.main_url)
    parity.concurrent(args.plugin_url, args.main_url)


if __name__ == "__main__":
    main()
