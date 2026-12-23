# Speculative Decoding

Inkling and Ouro can propose candidate tokens from an early Core pass and
verify them with deeper passes of the same model. The scheduler tracks
draft and target work. Draft outputs remain uncommitted until target
verification.

## Single-Candidate Mode

On Inkling, enable `--rlt-self-speculation`. The default draft count is one. For greedy
requests (`temperature=0`), an eligible decode step runs a shallow Core pass,
uses a draft Coda to propose, then resumes the target passes on the original
span; target Coda decides the sampled token and the scheduler records whether
it matches the proposal. For eligible stochastic requests (`temperature > 0`),
single-candidate mode reuses the width-2 Block path below, including draft
logits caching and rejection sampling. When Block verification is unavailable
or the request uses unsupported sampling features, stochastic requests fall
back to ordinary target sampling and honor their requested temperature. A
request at depth one has no deeper target work to verify.
[Serving flags](serving.md#launch-flags)

### Piggyback Draft Coda

Pass `--rlt-self-speculation --rlt-piggyback-draft-coda` (or set
`rlt_self_speculation=true` and `rlt_piggyback_draft_coda=true` in
`--additional-config`) to eliminate standalone draft Coda dispatches for
Inkling in single-candidate mode (`--rlt-speculative-tokens 1`, `K=1`).

- **Requirements and active window:** Applies only to greedy (`temperature=0`),
  non-adaptive Inkling decode requests with `depth_limit > 1` and
  Block-compatible sampling options when **2 to 8** running requests are active
  (`2 <= running <= 8`). Stochastic requests (`temperature > 0`) stay on
  ordinary target decode in this mode, so `profile_run()` keeps the device
  draft token IDs and skips reserving the FP32 draft logits cache.
- **Fallback when no Target Coda batch has room:** After CORE pass 0, an
  eligible request retains its shallow draft state and advances to CORE pass 1.
  If a ready single-token target Coda batch has remaining slot/token capacity
  and the request can reserve KV slots for its 2-token speculative block, the
  scheduler attaches the draft Coda row to that target Coda batch and then
  verifies the 2-token block through the deeper target passes. If no eligible
  target Coda batch arrives with room (or KV/slot capacity or the active-request
  window prevents attachment), the request simply continues ordinary CORE passes
  and drops the unused draft state without emitting a standalone draft Coda
  dispatch.
- **Latency trade-off:** Piggybacking improves committed throughput on
  heterogeneous depth workloads in the 2–8 active-request regime, but increases
  streaming inter-chunk p95 latency (and can add modest TTFT overhead when
  arrivals overlap active verification) because verified tokens commit in
  2-token bursts after target verification rather than one token per step.

## Block Mode

Set `--rlt-speculative-tokens N` along with self-speculation, where
`N > 1` (single-candidate mode with `N = 1` reuses the same path at width `2`
for eligible stochastic requests). The scheduler can reserve room for up to
`N + 1` verification positions, including the bonus or replacement position. It
bounds the width by context, remaining output and scheduled token limits. The
worker keeps draft tokens on the device while the target verifies the
block. The scheduler can recover ordinary decode when additional KV
cannot be reserved or the request's shape or sampling options do not fit
block execution.

Block mode supports Inkling and Ouro with per-pass KV, one GPU, the parallel
sizes and exclusions in [Compatibility](compatibility.md#feature-gates). Ouro
reads drafts from its first pass and verifies with the remaining passes using
the saved first-pass rows; adaptive early-exit and depth-one requests stay on
ordinary decode. With BF16 Ouro, wider verification can round nearly tied
logits differently from ordinary decode and change the committed token. Block
mode supports greedy sampling and stochastic sampling with temperature, top-k,
top-p, and min-p. Requests with features such as generated logprobs, penalties,
watermarking, or constrained token lists use the ordinary path. Larger blocks
require more verification rows and temporary cache capacity. Block mode
reserves FP32 draft logits before vLLM sizes the KV cache. The reservation
scales with the request slots, draft width, and vocabulary.

## Acceptance and Rejection

Greedy verification takes the longest matching prefix, then returns the
target token at the first mismatch or the bonus token if every draft
matches. Stochastic verification uses the filtered draft and target
probabilities with MRv2's rejection sampler. At the first rejection it samples
the positive part of the target probability minus the draft probability.
When every draft is accepted it samples the bonus token from the target.

The worker reports sampled and rejected counts. The scheduler commits the valid length and
uses it as the boundary for subsequent attention. Rejected suffix slots
can be overwritten while the physical pages remain allocated as needed.
[Worker verification](../vllm_rlt/worker/speculative.py) · [KV lifetime](kv-cache.md#speculative-writes-and-release)

## Scheduling and Graphs

Drafting, verification, and ordinary sampling have different output
contracts. The scheduler groups compatible query widths and
variants. The runner can use captures at supported uniform verification
shapes and fall back to eager for other shapes. Trace with
`--rlt-trace-steps` to see draft and block verdicts. Treat the hit rate and
accepted tokens per target as workload-dependent measurements.

The experimental `decode_pipeline` path is disabled by default and is an
internal setting. The supported launch controls are the flags above.
[Scheduling policy](scheduling-policy.md#operation-selection) · [CUDA Graphs](cuda-graphs.md)

## Historical experiment: drafting an alternate suffix

In the standalone Ouro-1.4B runtime, [PR #59](https://github.com/InferMatrixLab/vllm-rlt/pull/59)
tested drafting a second suffix when the two most likely draft tokens had
similar probabilities (`p1 - p2 <= 0.2`). A tighter gate also required
`p1 + p2 >= 0.4`. The verifier checked both suffixes. The alternate could
be used only if the first rejection landed at the fork and the target chose
the second candidate.

On L40S and B300, end-to-end throughput improved only at concurrency 1.
On B300 at draft depth 1 and concurrency 8, the original gate reduced the
number of rounds from 2,109 to 1,983, but increased the number of token rows
verified from 10,396 to 12,568. Throughput fell from 393.05 to 361.17 tokens/s.
The tighter gate raised the branch hit rate from 21.1% to 29.7%, yet fewer
alternates were used (131 vs. 193). The implementation stayed out of the runtime.

On L40S, the plain and branching runs had the same GSM8K and HumanEval scores.
Only 5 of 164 HumanEval tasks triggered a fork at draft depth 1, and only 1 at
depth 2. The GSM8K runs did not record per-task fork counts.
[L40S results](https://github.com/InferMatrixLab/vllm-rlt/pull/59#issuecomment-6096514596) · [B300 results](https://github.com/InferMatrixLab/vllm-rlt/pull/59#issuecomment-6139829875) · [Raw runs and profiles](https://github.com/prettygirlisnotme/vllm-rlt/releases/tag/pr59-review-evidence-20261010)
