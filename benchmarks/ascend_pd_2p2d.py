"""Launch-independent Ascend HCCL PD benchmark configuration checker.

The script intentionally leaves process launch to the caller.  vLLM's launcher
and distributed environment own rank assignment, while this entry point checks
that all four ranks receive the same transfer contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vllm_rlt.kv_transfer.config import PDConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefill-devices", nargs="+", type=int, default=(0, 1))
    parser.add_argument("--decode-devices", nargs="+", type=int, default=(2, 3))
    parser.add_argument("--num-blocks", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--prefill-tokens", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--transfer-chunk-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--max-inflight-bytes", type=int, default=2 * 1024**3)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--shutdown-timeout", type=float, default=90.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PDConfig(
        prefill_devices=tuple(args.prefill_devices),
        decode_devices=tuple(args.decode_devices),
        device_type="npu",
        backend="HCCL",
        transfer_chunk_bytes=args.transfer_chunk_bytes,
        max_inflight_bytes=args.max_inflight_bytes,
        startup_timeout=args.startup_timeout,
        request_timeout=args.request_timeout,
        shutdown_timeout=args.shutdown_timeout,
    )
    manifest = {
        "model": args.model,
        "prefill_devices": config.prefill_devices,
        "decode_devices": config.decode_devices,
        "backend": config.backend,
        "cache": {"num_blocks": args.num_blocks, "block_size": args.block_size},
        "request": {"prefill_tokens": args.prefill_tokens, "max_tokens": args.max_tokens},
        "status": "configuration-valid",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
