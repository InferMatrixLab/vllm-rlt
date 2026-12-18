"""Ouro RFC 3.2 isolated single-layer CUDA probe; not a Plugin2 server benchmark."""

import hashlib
import json
import math
import statistics
import subprocess

import torch
from oracle import capture, correct
from oracle import dense as cpu_dense

D, H = 128, 16
torch.backends.cuda.matmul.allow_tf32 = False


def scores(q, k):
    return torch.matmul(k.float(), q.float().unsqueeze(-1)).squeeze(-1) / math.sqrt(D)


def value(p, v):
    return torch.matmul(p.unsqueeze(-2), v.float()).squeeze(-2)


def dense(q, k, v):
    return value(scores(q, k).softmax(-1), v)


def gather(x, i):
    return x.gather(-2, i.unsqueeze(-1).expand(*i.shape, x.shape[-1]))


def selection(s, count):
    # Stable, ties choose the lowest logical key position.
    return s.argsort(dim=-1, descending=True, stable=True)[..., :count].contiguous()


def reference(p, v, i, o):
    w = p.gather(-1, i)
    return w.sum(-1, keepdim=True), o - value(w, gather(v, i))


def consume(q, k, v, i, mass, residual):
    return residual + mass * dense(q, gather(k, i), gather(v, i))


def fixture(b, h, n, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)

    def rnd(*shape):
        return torch.randn(shape, generator=gen, device="cuda", dtype=torch.bfloat16)

    return [(rnd(b, h, D), rnd(b, h, n, D), rnd(b, h, n, D)) for _ in range(4)]


def execute(x, count, mode, external=None, marks=None):
    def mark(name):
        if marks is not None:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            marks.append((name, ev))

    mark("start")
    o1 = dense(*x[0])
    mark("pass1_dense")
    if mode == "dense":
        arm = [o1]
        for j, (q, k, v) in enumerate(x[1:], 2):
            arm.append(dense(q, k, v))
            mark(f"pass{j}_dense")
        return arm, None
    q, k, v = x[1]
    s = scores(q, k)
    p = s.softmax(-1)
    o2 = value(p, v)
    mark("pass2_dense")
    i = selection(s, count) if mode == "online" else external
    mark("selection")
    m, r = reference(p, v, i, o2)
    mark("reference_stats")
    out = [o1, o2]
    for j, (q, k, v) in enumerate(x[2:], 3):
        sk, sv = gather(k, i), gather(v, i)
        mark(f"pass{j}_kv_gather")
        out.append(r + m * dense(q, sk, sv))
        mark(f"pass{j}_attention_correction")
    return out, i


def maximum(a, b):
    return max((i - j).abs().max().item() for i, j in zip(a, b))


def run_small():
    k = 2
    x = fixture(2, 2, 6, 1234)
    out, i = execute(x, k, "online")
    full, _ = execute(x, k, "dense")
    inputs = [(q.cpu().tolist(), key.cpu().tolist(), v.cpu().tolist()) for q, key, v in x]
    keys = i.cpu().tolist()
    full_errors, sparse_errors = [], []
    for b in range(2):
        for h in range(2):
            rows = [(q[b][h], dict(enumerate(zip(key[b][h], v[b][h])))) for q, key, v in inputs]
            for j, (q, kv) in enumerate(rows):
                expected = cpu_dense(q, kv, 5)
                full_errors.extend(abs(a - b) for a, b in zip(expected, full[j][b, h].tolist()))
            ref = capture(*rows[1], 5, k)
            assert tuple(keys[b][h]) == ref.keys
            for j in (2, 3):
                exp = correct(*rows[j], ref)
                sparse_errors.extend(abs(a - b) for a, b in zip(exp, out[j][b, h].tolist()))
    _, ik = execute(x, 6, "online")
    all_out, _ = execute(x, 6, "precomputed", ik)
    all_err = maximum(full, all_out)
    assert max(full_errors + sparse_errors + [all_err]) < 2e-6

    # Separate non-monotonic page layouts per pass/request, with permuted request rows.
    ix = torch.tensor([[[4, 5], [1, 4]], [[3, 5], [0, 4]]], device="cuda")
    tables = [
        torch.tensor([[9, 2], [1, 4]], device="cuda"),
        torch.tensor([[3, 8], [6, 0]], device="cuda"),
    ]
    order = torch.tensor([1, 0], device="cuda")
    for t, (_, kk, vv) in zip(tables, x[1:3]):
        for z in (kk, vv):
            pool = torch.full((10, 2, 4, D), float("nan"), dtype=z.dtype, device="cuda")
            pos = torch.arange(6, device="cuda")
            for b in range(2):
                pool[t[b, pos // 4], :, pos % 4, :] = z[b].transpose(0, 1)
            ids = ix[order]
            phys = t[order].gather(-1, (ids // 4).flatten(1)).reshape(ids.shape)
            heads = torch.arange(2, device="cuda")[None, :, None]
            actual = pool[phys, heads, ids % 4, :]
            assert torch.equal(actual, gather(z[order], ids))
    return dict(
        cpu_dense_max_abs=max(full_errors),
        cpu_sparse_max_abs=max(sparse_errors),
        all_keys_max_abs=all_err,
        cpu_selected_heads=4,
        paged_kv_layout_reorder="exact",
    )


def sample(x, count, mode, i, reps=27):
    for _ in range(6):
        execute(x, count, mode, i)
    torch.cuda.synchronize()
    pairs = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        execute(x, count, mode, i)
        b.record()
        pairs.append((a, b))
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) for a, b in pairs)
    detail = {}
    for _ in range(9):
        marks = []
        execute(x, count, mode, i, marks)
        marks[-1][1].synchronize()
        for (_, a), (name, b) in zip(marks, marks[1:]):
            detail.setdefault(name, []).append(a.elapsed_time(b))
    return dict(
        p50_ms=statistics.median(ts),
        p90_ms=ts[math.ceil(0.9 * len(ts)) - 1],
        phase_p50_ms={k: statistics.median(v) for k, v in detail.items()},
    )


def main():
    print(
        json.dumps(
            dict(
                kind="single-layer fixed synthetic CUDA attention; not TPOT",
                dtype="BF16 Q/K/V, FP32 score/softmax/accumulation",
                torch=torch.__version__,
                cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0),
                capability=torch.cuda.get_device_capability(0),
                driver=subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
                ).strip(),
                repetitions=27,
                num_heads=H,
                head_dim=D,
                warmup=6,
                pair_order="dense,precomputed,online",
                copy_timing="excluded; precomputed IDs round-tripped via CPU outside timing",
            )
        ),
        flush=True,
    )
    print(json.dumps(dict(tiny=run_small())), flush=True)
    for n in (512, 2048, 8192):
        for b in (1, 4):
            torch.cuda.reset_peak_memory_stats()
            x = fixture(b, H, n, n + b)
            k = math.ceil(n * 0.1)
            _, i = execute(x, k, "online")
            host = i.to(device="cpu", dtype=torch.int32).contiguous()
            i2 = host.to(device="cuda", dtype=torch.int64)
            online, actual = execute(x, k, "online")
            pre, expected = execute(x, k, "precomputed", i2)
            full, _ = execute(x, k, "dense")
            assert torch.equal(actual, expected)
            same = maximum(online, pre)
            assert same == 0
            checks = 0
            for q in range(8):
                ix = q % (b * H)
                layer, head = divmod(ix, H)
                idx = expected[layer, head]
                assert idx.unique().numel() == k and int(idx.min()) >= 0 and int(idx.max()) < n
                checks += 1
            results = {m: sample(x, k, m, i2) for m in ("dense", "precomputed", "online")}
            out = dict(
                context=n,
                concurrency=b,
                k=k,
                matching_positions=b * H * k,
                index_sha256=hashlib.sha256(host.numpy().tobytes()).hexdigest(),
                checked_index_rows=checks,
                precomputed_online_max_abs=same,
                consumer_dense_max_abs=maximum(full[2:], pre[2:]),
                index_int32_bytes=host.numel() * host.element_size(),
                pytorch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                timings=results,
            )
            print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
