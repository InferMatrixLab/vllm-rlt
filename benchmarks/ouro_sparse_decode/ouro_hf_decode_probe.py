"""Real-weight Ouro BF16 diagnostic with HF eager hook, not Plugin2 or TPOT."""

import hashlib
import importlib
import json
import math
import re
from pathlib import Path

import torch
import transformers
from h20_oracle_probe import consume, reference, scores, selection, value
from transformers import AutoModelForCausalLM, AutoTokenizer

FIXED_SHA = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
torch.backends.cuda.matmul.allow_tf32 = False


class Probe:
    def __init__(self, model):
        self.layers = model.config.num_hidden_layers
        assert self.layers == 24 and model.model.total_ut_steps == 4
        self.mod = importlib.import_module(model.__class__.__module__)
        self.native = self.mod.eager_attention_forward
        self.mode = "dense"
        self.active = False
        self.ref = {}
        self.hits = 0
        self.mod.eager_attention_forward = self.attention

    def attention(self, module, q, k, v, mask, **kw):
        if not self.active:
            return self.native(module, q, k, v, mask, **kw)
        depth, layer_idx = divmod(self.calls, self.layers)
        assert layer_idx == module.layer_idx and depth < 4 and q.shape[2] == 1
        assert q.shape[:2] == k.shape[:2] and k.shape == v.shape and k.shape[2] == self.length
        self.calls += 1
        if self.mode == "dense" or depth == 0:
            return self.native(module, q, k, v, mask, **kw)
        q = q.squeeze(2)
        key = (self.step, layer_idx)
        if depth == 1:
            s = scores(q, k)
            p = s.softmax(-1)
            n = max(1, math.ceil(self.ratio * self.length))
            if self.mode == "precomputed":
                ix = self.external[key]
            else:
                ix = selection(s, n)
                self.trace[key] = ix
            assert ix.shape == (*q.shape[:2], n)
            self.ref[layer_idx] = (ix, *reference(p, v, ix, value(p, v)))
            return self.native(module, q.unsqueeze(2), k, v, mask, **kw)
        self.hits += 1
        out = consume(q, k, v, *self.ref[layer_idx])
        return out[:, None, :, :].to(q.dtype).contiguous(), None

    @torch.inference_mode()
    def run(self, model, ids, mode, steps, forced=None, ext=None, ratio=0.1, tokenizer=None):
        self.mode = mode
        self.external = ext
        self.ratio = ratio
        self.trace = {}
        self.hits = 0
        self.active = False
        self.ref = {}
        t = torch.tensor([ids], device="cuda")
        output = model(input_ids=t, use_cache=True, logits_to_keep=1)
        logits = []
        generated = []
        reason = "cap"
        for i in range(steps):
            log = output.logits[:, -1, :].float().cpu()[0]
            logits.append(log)
            tid = int(log.argmax()) if forced is None else forced[i]
            generated.append(tid)
            if forced is None and tokenizer is not None:
                if tid == tokenizer.eos_token_id:
                    reason = "eos"
                    break
                if "Q:" in tokenizer.decode(generated):
                    reason = "stop_Q_colon"
                    break
            if i + 1 == steps:
                break
            self.active = True
            self.calls = 0
            self.step = i
            self.length = len(ids) + i + 1
            self.ref = {}
            output = model(
                input_ids=torch.tensor([[tid]], device="cuda"),
                past_key_values=output.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            assert self.calls == 4 * self.layers
        self.active = False
        return torch.stack(logits), generated, reason, self.trace, self.hits


def metrics(base, arm):
    delta = (base - arm).abs()
    p = base.log_softmax(-1)
    q = arm.log_softmax(-1)
    ks = (p.exp() * (p - q)).sum(-1)
    ga = base.argmax(-1)
    gb = arm.argmax(-1)
    return dict(
        max_abs_logit=float(delta.max()),
        mean_kl=float(ks.mean()),
        top1_match=int((ga == gb).sum()),
        rows=base.shape[0],
        first_different_top1=next((i for i, (x, y) in enumerate(zip(ga, gb)) if x != y), None),
    )


def msg(**x):
    print(json.dumps(x, ensure_ascii=True), flush=True)


def main():
    model = (
        AutoModelForCausalLM.from_pretrained(
            "./model",
            trust_remote_code=True,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .eval()
        .cuda()
    )
    tok = AutoTokenizer.from_pretrained("./model", local_files_only=True)
    probe = Probe(model)
    assert model.config.num_attention_heads == model.config.num_key_value_heads == 16
    msg(
        kind="HF eager real-weight canary; not Plugin2",
        model_revision=FIXED_SHA,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        weight_dtype=str(next(model.parameters()).dtype),
        layers=probe.layers,
        loops=model.model.total_ut_steps,
        context=512,
    )
    ids = [(31 * i + 37) % 4093 + 32 for i in range(512)]
    baseline, forced, _, _, _ = probe.run(model, ids, "dense", 16)
    online, _, _, trace, n = probe.run(model, ids, "online", 16, forced)
    assert n == 15 * 24 * 2 and len(trace) == 15 * 24
    packed = [v.cpu().to(torch.int32) for v in trace.values()]
    path = Path("real_indices.pt")
    torch.save(packed, path)
    restored = [v.cuda().long() for v in torch.load(path, weights_only=True)]
    assert len(restored) == len(packed) and all(
        torch.equal(a.cpu().to(torch.int32), b) for a, b in zip(restored, packed)
    )
    pre, _, _, _, n2 = probe.run(model, ids, "precomputed", 16, forced, dict(zip(trace, restored)))
    assert n2 == n and torch.equal(pre, online)
    _, _, _, again, n3 = probe.run(model, ids, "online", 16, forced)
    assert n3 == n and all(torch.equal(v, again[k]) for k, v in trace.items())
    allkeys, _, _, _, n4 = probe.run(model, ids, "online", 4, forced[:4], ratio=1.0)
    msg(
        kind="forced real-weight replay",
        forced_tokens=forced,
        sparse_consumer_layer_calls_per_arm=n,
        sparse_key_rows=len(trace) * 16,
        matched_index_values=sum(v.numel() for v in packed),
        index_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        dense_vs_sparse=metrics(baseline, online),
        online_vs_precomputed=metrics(online, pre),
        full_retention_vs_dense=metrics(baseline[:4], allkeys),
        full_retention_sparse_calls=n4,
    )
    prompt = (
        "Q: Jane has 2 apples and buys 3 more. How many apples does she have?\n"
        "A: 2 + 3 = 5. The answer is 5.\n\n"
        "Q: Bill starts on the 3rd floor. He goes to a floor four times his starting floor, "
        "then goes up 6 floors. What floor is he on now?\nA:"
    )
    ids = tok(prompt, add_special_tokens=False).input_ids
    b, bids, br, _, _ = probe.run(model, ids, "dense", 64, tokenizer=tok)
    o, oids, orr, _, h = probe.run(model, ids, "online", 64, tokenizer=tok)

    def describe(ts, why):
        s = tok.decode(ts).split("Q:", 1)[0]
        found = re.search(r"The answer is\s+(\d+)", s, re.I)
        return dict(
            reason=why, output_tokens=len(ts), answer=found.group(1) if found else None, text=s
        )

    msg(
        kind="one free-generation sanity prompt, not a quality benchmark",
        expected_answer=18,
        dense=describe(bids, br),
        online=describe(oids, orr),
        sparse_consumer_layer_calls=h,
    )


if __name__ == "__main__":
    main()
