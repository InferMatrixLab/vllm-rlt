# SPDX-License-Identifier: Apache-2.0
"""ARLoop numerical, AttnRes operator, checkpoint, and engine-lifecycle regressions."""

import json

import pytest
import torch

from tests.reference.arloop import dense_arloop_reference
from vllm_rlt import (
    CacheConfig,
    ExecutionConfig,
    ExitConfig,
    SamplingParams,
    SchedulerConfig,
    SpeculativeConfig,
)
from vllm_rlt.core.kv_cache_manager import KVCacheManager
from vllm_rlt.engine.llm_engine import LLMEngine
from vllm_rlt.kernels.attnres import attnres_route_torch
from vllm_rlt.models import ARLoopConfig, ARLoopForCausalLM, AutoModelForCausalLM


def tiny_arloop_config(**overrides) -> ARLoopConfig:
    values = dict(
        vocab_size=64,
        d_model=32,
        intermediate_size=64,
        physical_layers=4,
        loop_count=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rope_theta=50000.0,
        rope_condense_ratio=1,
        rms_norm_eps=1e-5,
        attnres_block_size=4,
        sw_blocks=3,
        qk_norm=True,
        embedding_scale=1.0,
        logit_softcap=None,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    )
    values.update(overrides)
    return ARLoopConfig(**values)


@pytest.fixture
def model():
    torch.manual_seed(42)
    return ARLoopForCausalLM(tiny_arloop_config()).eval()


def make_cache(model, device="cpu", backend="torch"):
    config = model.config
    return KVCacheManager(
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        num_blocks=128,
        block_size=2,
        max_loops=config.total_ut_steps,
        device=device,
        dtype=next(model.parameters()).dtype,
        backend=backend,
    )


def test_arloop_config_matches_official_0p6b_and_1p2b_schemas():
    cfg_0p6b = ARLoopConfig.from_dict(
        {
            "architectures": ["ARLoopForCausalLM"],
            "attnres_block_size": 18,
            "auto_map": {
                "AutoConfig": "configuration_arloop.ARLoopConfig",
                "AutoModelForCausalLM": "modeling_arloop.ARLoopForCausalLM",
            },
            "bos_token_id": 0,
            "dtype": "bfloat16",
            "embedding_scale": 1.0,
            "eos_token_id": 0,
            "head_dim": 96,
            "hidden_size": 1536,
            "intermediate_size": 4608,
            "logit_softcap": None,
            "loop_count": 3,
            "max_position_embeddings": 4096,
            "model_type": "arloop",
            "num_attention_heads": 16,
            "num_hidden_layers": 54,
            "num_key_value_heads": 4,
            "pad_token_id": 0,
            "physical_layers": 18,
            "qk_norm": True,
            "rms_norm_eps": 1e-5,
            "rope_condense_ratio": 1,
            "rope_theta": 50000,
            "sw_blocks": 3,
            "tie_word_embeddings": True,
            "transformers_version": "5.12.1",
            "use_cache": True,
            "vocab_size": 49152,
            "torch_dtype": "bfloat16",
        }
    )
    assert cfg_0p6b.num_hidden_layers == 18
    assert cfg_0p6b.total_ut_steps == 3
    assert cfg_0p6b.d_model == 1536
    assert cfg_0p6b.kv_dim == 384
    assert cfg_0p6b.hidden_size == 4 * 1536 + 384

    cfg_1p2b = ARLoopConfig.from_dict(
        {
            "architectures": ["ARLoopForCausalLM"],
            "attnres_block_size": 24,
            "bos_token_id": 0,
            "embedding_scale": 1.0,
            "eos_token_id": 0,
            "head_dim": 128,
            "hidden_size": 2048,
            "intermediate_size": 5632,
            "logit_softcap": None,
            "loop_count": 3,
            "max_position_embeddings": 4096,
            "model_type": "arloop",
            "num_attention_heads": 16,
            "num_hidden_layers": 72,
            "num_key_value_heads": 4,
            "pad_token_id": 0,
            "physical_layers": 24,
            "qk_norm": True,
            "rms_norm_eps": 1e-5,
            "rope_condense_ratio": 1,
            "rope_theta": 50000,
            "sw_blocks": 3,
            "tie_word_embeddings": True,
            "vocab_size": 49152,
        }
    )
    assert cfg_1p2b.num_hidden_layers == 24
    assert cfg_1p2b.total_ut_steps == 3
    assert cfg_1p2b.hidden_size == 4 * 2048 + 512
    assert ARLoopConfig.from_dict(cfg_1p2b.to_dict()) == cfg_1p2b


def test_arloop_config_rejects_invalid_values():
    with pytest.raises(ValueError, match="d_model >= 32"):
        tiny_arloop_config(d_model=16, num_attention_heads=2, head_dim=8)
    with pytest.raises(ValueError, match="even integer >= 2"):
        tiny_arloop_config(attnres_block_size=3)
    with pytest.raises(ValueError, match="divisible by attnres_block_size"):
        tiny_arloop_config(physical_layers=3, attnres_block_size=4)
    with pytest.raises(ValueError, match="tied-embedding"):
        tiny_arloop_config(tie_word_embeddings=False)
    with pytest.raises(ValueError, match="num_hidden_layers"):
        ARLoopConfig.from_dict({**tiny_arloop_config().to_dict(), "num_hidden_layers": 99})
    with pytest.raises(ValueError, match="Unsupported ARLoop configuration fields"):
        ARLoopConfig.from_dict({**tiny_arloop_config().to_dict(), "unknown_flag": True})
    with pytest.raises(ValueError, match="Quantized"):
        ARLoopConfig.from_dict(
            {**tiny_arloop_config().to_dict(), "quantization_config": {"quant_method": "fp8"}}
        )


def test_attnres_route_torch_respects_mask_and_output_norm():
    torch.manual_seed(0)
    slots = torch.randn(3, 4, 32)
    # Put extreme values in masked slots to verify masking suppresses them completely.
    slots[0, 1:3] = 1e6
    queries = torch.randn(3, 32)
    norm_w = torch.randn(3, 32)
    out_w = torch.randn(32)
    mask = torch.tensor(
        [
            [True, False, False, True],
            [True, False, True, True],
            [False, True, True, True],
        ]
    )
    actual = attnres_route_torch(slots, queries, norm_w, mask, 1e-5, output_norm_weight=out_w)
    for row in range(3):
        active = slots[row, mask[row]].unsqueeze(0)
        expected = attnres_route_torch(
            active,
            queries[row : row + 1],
            norm_w[row : row + 1],
            torch.ones((1, active.shape[1]), dtype=torch.bool),
            1e-5,
            output_norm_weight=out_w,
        )
        torch.testing.assert_close(actual[row : row + 1], expected, atol=1e-6, rtol=1e-5)

    empty = attnres_route_torch(slots[:0], queries[:0], norm_w[:0], mask[:0], 1e-5)
    assert empty.shape == (0, 32)


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("sw_blocks", [1, 3])
@pytest.mark.parametrize("qk_norm", [True, False])
def test_prelude_core_coda_matches_independent_dense(parallel, sw_blocks, qk_norm):
    torch.manual_seed(11)
    model = ARLoopForCausalLM(
        tiny_arloop_config(
            sw_blocks=sw_blocks,
            qk_norm=qk_norm,
            embedding_scale=1.25,
            logit_softcap=30.0,
        )
    ).eval()
    tokens = torch.tensor([4, 7, 9, 3, 12, 5])
    expected_logits = dense_arloop_reference(model, tokens)
    cache = make_cache(model)
    assert cache.allocate("req", len(tokens))

    chunks = [list(range(len(tokens)))] if parallel else [[i] for i in range(len(tokens))]
    for positions in chunks:
        hidden = model.prelude(tokens[positions])
        for depth in range(model.config.total_ut_steps):
            hidden, gate = model.recurrent(
                hidden,
                ["req"] * len(positions),
                [depth] * len(positions),
                positions,
                cache,
            )
            assert gate is not None and torch.all(gate < -1e3)
        logits = model.coda(hidden)
        torch.testing.assert_close(logits, expected_logits[positions], atol=1e-5, rtol=1e-5)
        for pos in positions:
            cache.finalize_token("req", pos, model.config.total_ut_steps - 1)

    cache.free("req")
    assert cache.num_used_blocks == 0


def test_mixed_depth_cdb_batch_matches_dense_reference(model):
    """Run rows at depths 0, 1, and 2 simultaneously inside one recurrent_prepared call."""
    prompts = {
        "r0": torch.tensor([5, 8, 2]),
        "r1": torch.tensor([11, 3, 6]),
        "r2": torch.tensor([9, 4, 7]),
    }
    expected = {name: dense_arloop_reference(model, toks) for name, toks in prompts.items()}
    cache = make_cache(model)
    for name, toks in prompts.items():
        assert cache.allocate(name, len(toks))
        # Prefill positions 0..1 fully to create distinct KV histories.
        hidden = model.prelude(toks[:2])
        for depth in range(model.config.total_ut_steps):
            hidden, _ = model.recurrent(hidden, [name, name], [depth, depth], [0, 1], cache)
        for pos in (0, 1):
            cache.finalize_token(name, pos, model.config.total_ut_steps - 1)

    # Stagger the 3 requests on position 2: r2 reaches depth 2, r1 depth 1, r0 depth 0.
    h2 = model.prelude(prompts["r2"][2:3])
    h2, _ = model.recurrent(h2, ["r2"], [0], [2], cache)
    h2, _ = model.recurrent(h2, ["r2"], [1], [2], cache)

    h1 = model.prelude(prompts["r1"][2:3])
    h1, _ = model.recurrent(h1, ["r1"], [0], [2], cache)

    h0 = model.prelude(prompts["r0"][2:3])

    # Single mixed-depth recurrent batch: depths [2, 1, 0] together!
    mixed_hidden = torch.cat((h2, h1, h0), dim=0)
    mixed_out, _ = model.recurrent(mixed_hidden, ["r2", "r1", "r0"], [2, 1, 0], [2, 2, 2], cache)
    h2_done, h1_d2, h0_d1 = mixed_out.split(1, dim=0)

    # Finish r1 (depth 2) and r0 (depths 1, 2) in another mixed-depth batch [2, 1].
    mixed2_out, _ = model.recurrent(
        torch.cat((h1_d2, h0_d1), dim=0), ["r1", "r0"], [2, 1], [2, 2], cache
    )
    h1_done, h0_d2 = mixed2_out.split(1, dim=0)
    h0_done, _ = model.recurrent(h0_d2, ["r0"], [2], [2], cache)

    for name, final_state in (("r2", h2_done), ("r1", h1_done), ("r0", h0_done)):
        logits = model.coda(final_state)
        torch.testing.assert_close(logits, expected[name][2:3], atol=1e-5, rtol=1e-5)
        cache.finalize_token(name, 2, model.config.total_ut_steps - 1)
        cache.free(name)
    assert cache.num_used_blocks == 0


@pytest.mark.parametrize("sharded", [False, True])
def test_strict_checkpoint_and_auto_dispatch_roundtrip(tmp_path, model, sharded):
    from safetensors.torch import save_file

    (tmp_path / "config.json").write_text(json.dumps(model.config.to_dict()))
    weights = {name: value.clone().contiguous() for name, value in model.named_parameters()}
    names = list(weights)
    groups = [names[: len(names) // 2], names[len(names) // 2 :]] if sharded else [names]
    mapping = {}
    for idx, group in enumerate(groups):
        filename = (
            f"model-{idx:05d}-of-{len(groups):05d}.safetensors" if sharded else "model.safetensors"
        )
        save_file({name: weights[name] for name in group}, tmp_path / filename)
        mapping.update(dict.fromkeys(group, filename))
    if sharded:
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))

    loaded = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32)
    assert isinstance(loaded, ARLoopForCausalLM)
    for name, expected in weights.items():
        torch.testing.assert_close(loaded.state_dict()[name], expected, rtol=0, atol=0)
    # Verify stacked norm table was refreshed after loading.
    tokens = torch.tensor([3, 7, 11])
    torch.testing.assert_close(
        dense_arloop_reference(loaded, tokens),
        dense_arloop_reference(model, tokens),
        rtol=0,
        atol=0,
    )


def test_strict_checkpoint_rejects_missing_or_unexpected_tensors(tmp_path, model):
    from safetensors.torch import save_file

    (tmp_path / "config.json").write_text(json.dumps(model.config.to_dict()))
    weights = {name: value.clone().contiguous() for name, value in model.named_parameters()}
    missing = dict(weights)
    missing.pop("final_attnres_query")
    save_file(missing, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Missing checkpoint tensors"):
        ARLoopForCausalLM.from_pretrained(tmp_path, dtype=torch.float32)

    extra = dict(weights)
    extra["lm_head.weight"] = weights["transformer.wte.weight"].clone()
    save_file(extra, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="Unexpected checkpoint tensor"):
        ARLoopForCausalLM.from_pretrained(tmp_path, dtype=torch.float32)


@pytest.mark.parametrize("mode", ["refill", "no_refill", "mixed"])
@pytest.mark.parametrize("padded", [False, True])
def test_llm_engine_generation_matches_serial_and_reclaims_kv(model, mode, padded):
    prompts = {"a": [4, 7, 3, 9, 2], "b": [11, 5, 6]}

    def run(names):
        engine = LLMEngine(
            model,
            cache_config=CacheConfig(num_blocks=128, block_size=2),
            scheduler_config=SchedulerConfig(
                mode=mode,
                max_num_seqs=3,
                max_num_batched_tokens=8,
                prefill_chunk_size=3,
            ),
            execution_config=ExecutionConfig(static_buffers=padded, pad_to_power_of_two=padded),
        )
        for name in names:
            engine.add_request(
                name,
                prompts[name],
                SamplingParams(max_tokens=4, ignore_eos=True, temperature=0.0),
            )
        finished = {}
        while engine.has_unfinished_requests():
            for output in engine.step():
                if output.finished:
                    finished[output.request_id] = (output.token_ids, output.exit_depths)
        assert engine.cache_manager.num_used_blocks == 0
        return finished

    serial = run(["a"]) | run(["b"])
    batched = run(["a", "b"])
    assert batched == serial
    assert all(depths == [3] * 4 for _, depths in batched.values())


def test_arloop_engine_enforces_fixed_loop_and_kv_guardrails(model):
    with pytest.raises(ValueError, match="last_exited"):
        LLMEngine(model, cache_config=CacheConfig(num_blocks=64, block_size=2, layout="shared"))
    with pytest.raises(ValueError, match="ouro exit mode"):
        LLMEngine(
            model,
            cache_config=CacheConfig(num_blocks=64, block_size=2),
            exit_config=ExitConfig(mode="ouro_delayed"),
        )
    with pytest.raises(ValueError, match="speculative decoding"):
        LLMEngine(
            model,
            cache_config=CacheConfig(num_blocks=64, block_size=2),
            speculative_config=SpeculativeConfig(
                num_speculative_tokens=2, draft_loops=2, target_loops=3
            ),
        )
    engine = LLMEngine(model, cache_config=CacheConfig(num_blocks=64, block_size=2))
    with pytest.raises(ValueError, match="max_loops must match"):
        engine.add_request("r", [2, 3], SamplingParams(max_tokens=2, max_loops=2))


@pytest.mark.gpu
@pytest.mark.parametrize("width", [1536, 2048])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_onorm", [False, True])
def test_attnres_triton_matches_torch_reference(width, dtype, has_onorm):
    from vllm_rlt.kernels.attnres import attnres_route_triton

    torch.manual_seed(7)
    device = torch.device("cuda")
    num_tokens, num_slots, num_sublayers, num_eff = 13, 4, 12, 6
    slots = torch.randn(num_tokens, num_slots, width, device=device, dtype=dtype)
    q_table = torch.randn(num_sublayers, width, device=device, dtype=dtype)
    w_table = torch.randn(num_sublayers, width, device=device, dtype=dtype)
    m_table = torch.tensor(
        [
            [True, False, False, True],
            [True, False, True, True],
            [True, True, True, True],
            [True, False, False, True],
            [False, True, False, True],
            [True, True, True, True],
        ],
        device=device,
        dtype=torch.bool,
    )
    sub_idx = torch.randint(0, num_sublayers, (num_tokens,), device=device, dtype=torch.long)
    eff_idx = torch.randint(0, num_eff, (num_tokens,), device=device, dtype=torch.long)
    ow = torch.randn(width, device=device, dtype=dtype) if has_onorm else None

    actual = attnres_route_triton(
        slots,
        q_table,
        w_table,
        m_table,
        1e-5,
        sublayer_idx=sub_idx,
        effective_idx=eff_idx,
        output_norm_weight=ow,
    )
    expected = attnres_route_torch(
        slots,
        q_table.index_select(0, sub_idx),
        w_table.index_select(0, sub_idx),
        m_table.index_select(0, eff_idx),
        1e-5,
        output_norm_weight=ow,
    )
    atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    rtol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    # Shared (non-indexed) coda path
    actual_coda = attnres_route_triton(
        slots, q_table[0], w_table[0], m_table[2], 1e-5, output_norm_weight=ow
    )
    expected_coda = attnres_route_torch(
        slots, q_table[0], w_table[0], m_table[2], 1e-5, output_norm_weight=ow
    )
    torch.testing.assert_close(actual_coda, expected_coda, atol=atol, rtol=rtol)
