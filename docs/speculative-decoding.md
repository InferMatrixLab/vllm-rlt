# Speculative Decoding

Inkling can use the early Core state to propose candidate output tokens
and use deeper passes of the same model to verify them. The scheduler
tracks which Coda work is drafting or verifying. Draft outputs remain
uncommitted until target verification.

## Single-Candidate Mode

Enable `--rlt-self-speculation` and use greedy sampling with
`temperature=0`. The default draft count is one. An eligible decode step
runs a shallow Core pass, uses a draft Coda to propose, then resumes the
target passes on the original span. Target Coda decides the sampled token.
The scheduler records whether it matches the proposal. A request at
depth one has no deeper target work to verify.
[Serving flags](serving.md#launch-flags)

## Block Mode

Set `--rlt-speculative-tokens N` along with self-speculation, where
`N > 1`. The scheduler can reserve room for up to `N + 1` verification
positions, including the bonus or replacement position. It bounds the
width by context, remaining output and scheduled token limits. The
worker keeps draft tokens on the device while the target verifies the
block. The scheduler can recover ordinary decode when additional KV
cannot be reserved or the request's shape or sampling options do not fit
block execution.

The service needs Inkling with per-pass KV, one GPU, the parallel sizes
and exclusions in [Compatibility](compatibility.md#feature-gates), and
greedy sampling. In block mode, requests with sampling features such
as generated logprobs, penalties, or constrained token lists may use
the ordinary path. Larger blocks also require more verification rows and
temporary cache capacity.

## Acceptance and Rejection

The verifier takes the longest contiguous prefix of equal draft and
target tokens. It returns that prefix plus the target token at the first
mismatch, or the bonus token if every draft matches. The worker reports
sampled and rejected counts. The scheduler commits the valid length and
uses it as the boundary for subsequent attention. Rejected suffix slots
can be overwritten while the physical pages remain allocated as needed.
[Worker verification](../vllm_rlt/worker/speculative.py) · [KV lifetime](kv-cache.md#speculative-writes-and-release)

## Scheduling and Graphs

Draft Coda, verification Coda, and ordinary sampling have different
output contracts. The scheduler groups compatible query widths and
variants. The runner can use captures at supported uniform verification
shapes and fall back to eager for other shapes. Trace with
`--rlt-trace-steps` to see draft and block verdicts. Treat the hit rate and
accepted tokens per target as workload-dependent measurements.

The experimental `decode_pipeline` path is disabled by default and is an
internal setting. The supported launch controls are the flags above.
[Scheduling policy](scheduling-policy.md#operation-selection) · [CUDA Graphs](cuda-graphs.md)
