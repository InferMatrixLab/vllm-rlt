"""Fused BF16 dense timing control for the standalone single-layer probe."""

import json
import statistics

import torch
from h20_oracle_probe import dense, fixture, maximum
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.inference_mode():
    for n in (512, 2048, 8192):
        for b in (1, 4):
            x = fixture(b, 16, n, n + b)

            def fused():
                return [
                    scaled_dot_product_attention(q.unsqueeze(2), k, v, is_causal=False).squeeze(2)
                    for q, k, v in x
                ]

            outputs = fused()
            err = maximum(outputs, [dense(*triple) for triple in x])
            for _ in range(8):
                fused()
            torch.cuda.synchronize()
            pairs = []
            for _ in range(35):
                a, z = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                fused()
                z.record()
                pairs.append((a, z))
            torch.cuda.synchronize()
            print(
                json.dumps(
                    dict(
                        context=n,
                        batch=b,
                        backend="pytorch_flash_sdpa",
                        p50_ms=statistics.median(a.elapsed_time(z) for a, z in pairs),
                        max_abs_vs_fp32=err,
                    )
                ),
                flush=True,
            )
