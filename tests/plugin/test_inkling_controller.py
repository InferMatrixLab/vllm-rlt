import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_rlt.config import LoopRuntimeConfig, validate_controller_config

FLAG = "rlt_inkling_batch_invariant_bmm"


def config():
    ns = SimpleNamespace
    return ns(
        model_config=ns(
            hf_config=ns(model_type="inkling2_loop"),
            hf_text_config=ns(
                model_type="inkling2_loop_text",
                num_hidden_layers=24,
                hidden_size=2304,
                loop_core_layers=range(6, 18),
                loop_share_cache=False,
                loop_config={"is_varloop": True},
                num_loop_passes=3,
            ),
            dtype=torch.bfloat16,
        ),
        parallel_config=ns(
            tensor_parallel_size=2,
            world_size=2,
            data_parallel_size=1,
            nnodes=1,
            enable_expert_parallel=False,
            use_ubatching=False,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
        cache_config=ns(enable_prefix_caching=False),
    )


def test_controller_option():
    for value in (True, False):
        opt = LoopRuntimeConfig.from_additional_config({FLAG: value, "rlt_trace_steps": True})
        assert opt.inkling_batch_invariant_bmm is value and opt.trace_steps
    assert not LoopRuntimeConfig(True, False, 1, 32).inkling_batch_invariant_bmm
    assert LoopRuntimeConfig(True, False, 1, 32).prefill_window == 32
    for value in ("true", 1, None):
        with pytest.raises(ValueError, match=FLAG):
            LoopRuntimeConfig.from_additional_config({FLAG: value})


def test_disabled_model_state(monkeypatch):
    from vllm_rlt.models.inkling2.model_state import DefaultModelState, LoopInklingModelState

    monkeypatch.setattr(DefaultModelState, "__init__", lambda *args: None)
    monkeypatch.setitem(sys.modules, "vllm_rlt.models.inkling2.controller", None)
    model = SimpleNamespace()
    for cfg in ({}, {FLAG: False}):
        LoopInklingModelState(SimpleNamespace(additional_config=cfg), model, None, None)
    assert vars(model) == {}


@pytest.mark.parametrize(
    ("owner", "key", "value"),
    [
        ("model_config.hf_config", "model_type", "ouro"),
        ("model_config.hf_config", "model_type", "dory"),
        ("model_config.hf_text_config", "loop_share_cache", True),
        ("model_config.hf_text_config", "num_loop_passes", 2),
        ("model_config", "dtype", torch.float16),
        ("parallel_config", "tensor_parallel_size", 1),
        ("parallel_config", "nnodes", 2),
        ("", "lora_config", object()),
        ("", "speculative_config", object()),
        ("", "kv_transfer_config", object()),
        ("cache_config", "enable_prefix_caching", True),
    ],
)
def test_unsupported_controller_config(owner, key, value, monkeypatch):
    c = config()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 6))
    opt = LoopRuntimeConfig.from_additional_config({FLAG: True})
    validate_controller_config(c, opt, torch.device("cuda", 0))
    target = c
    for attr in filter(None, owner.split(".")):
        target = getattr(target, attr)
    setattr(target, key, value)
    with pytest.raises(ValueError, match="Controller BI BMM"):
        validate_controller_config(c, opt, torch.device("cuda", 0))


def test_binding_preserves_layers_and_rejects_partial_install():
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer

    from vllm_rlt.models.inkling2.controller import configure_model_controllers

    def model():
        layers = [None] * 6
        with torch.device("meta"):
            for _ in range(12):
                layer = Inkling2LoopDecoderLayer.__new__(Inkling2LoopDecoderLayer)
                torch.nn.Module.__init__(layer)
                layer.register_buffer(
                    "controller_down", torch.empty(4, 64, 4608, dtype=torch.bfloat16)
                )
                layer.register_buffer(
                    "controller_gain_forget", torch.empty(4, 4608, 64, dtype=torch.bfloat16)
                )
                layers.append(layer)
        return SimpleNamespace(loop_core=range(6, 18), layers=layers)

    a, b = model(), model()
    native = Inkling2LoopDecoderLayer.blend
    bmm = torch.bmm
    a.layers[-1].blend = lambda *args: None
    with pytest.raises(ValueError, match="Conflicting"):
        configure_model_controllers(a, torch.device("meta"))
    assert all("blend" not in vars(layer) for layer in a.layers[6:-1])
    del a.layers[-1].blend
    originals = [
        (layer.controller_down, layer.controller_gain_forget, tuple(layer.state_dict()))
        for layer in a.layers[6:]
    ]
    configure_model_controllers(a, torch.device("meta"))
    bound = [layer.blend for layer in a.layers[6:]]
    configure_model_controllers(a, torch.device("meta"))
    for layer, method, (down, up, keys) in zip(a.layers[6:], bound, originals):
        assert method is layer.blend and method.__self__ is layer
        assert down is layer.controller_down and up is layer.controller_gain_forget
        assert keys == tuple(layer.state_dict())
    assert native is Inkling2LoopDecoderLayer.blend and bmm is torch.bmm
    assert all("blend" not in vars(layer) for layer in b.layers[6:])


def test_device_and_speculation_guards(monkeypatch):
    from vllm import envs

    c = config()
    on = LoopRuntimeConfig(inkling_batch_invariant_bmm=True)
    for tp, capability in ((2, (8, 6)), (4, (9, 0))):
        c.parallel_config.tensor_parallel_size = c.parallel_config.world_size = tp
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _, cap=capability: cap)
        validate_controller_config(c, on, torch.device("cuda", 0))
    with pytest.raises(ValueError, match="three-pass Direct"):
        validate_controller_config(
            c,
            LoopRuntimeConfig(self_speculation=True, inkling_batch_invariant_bmm=True),
            torch.device("cuda", 0),
        )
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    with pytest.raises(ValueError, match="global BI"):
        validate_controller_config(c, on, torch.device("cuda", 0))
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (12, 0))
    for device in (torch.device("cpu"), torch.device("cuda", 0)):
        with pytest.raises(ValueError, match="SM86 or SM90"):
            validate_controller_config(c, on, device)
