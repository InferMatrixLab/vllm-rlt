import sys
from types import SimpleNamespace
from unittest.mock import Mock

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

    parent = Mock()
    monkeypatch.setattr(DefaultModelState, "__init__", parent)
    parser = Mock(side_effect=AssertionError("unexpected configuration parsing"))
    monkeypatch.setattr(LoopRuntimeConfig, "from_additional_config", parser)
    monkeypatch.setitem(sys.modules, "vllm_rlt.models.inkling2.controller", None)
    monkeypatch.setitem(sys.modules, "vllm_rlt.ops.batch_invariant_bmm", None)
    model = SimpleNamespace()
    for additional in (None, {}, {FLAG: False}):
        cfg = SimpleNamespace(additional_config=additional)
        LoopInklingModelState(cfg, model, None, None)
        parent.assert_called_with(cfg, model, None, None)
    parser.assert_not_called()
    assert vars(model) == {}


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_model_state_rejects_invalid_flag(value, monkeypatch):
    from vllm_rlt.models.inkling2 import model_state

    monkeypatch.setattr(model_state.DefaultModelState, "__init__", lambda *args: None)
    monkeypatch.setitem(sys.modules, "vllm_rlt.models.inkling2.controller", None)
    with pytest.raises(ValueError, match=FLAG):
        model_state.LoopInklingModelState(
            SimpleNamespace(additional_config={FLAG: value}), None, None, None
        )


@pytest.mark.parametrize(
    "unsupported", [None, "device", "tp", "global_bi", "prefix", "speculation"]
)
def test_model_state_validates_before_binding(unsupported, monkeypatch):
    from vllm import envs

    from vllm_rlt.models.inkling2 import model_state

    cfg = config()
    cfg.additional_config = {FLAG: True, "rlt_self_speculation": unsupported == "speculation"}
    cfg.cache_config.enable_prefix_caching = unsupported == "prefix"
    if unsupported == "tp":
        cfg.parallel_config.tensor_parallel_size = 1
    device = torch.device("cpu" if unsupported == "device" else "cuda:0")
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", unsupported == "global_bi")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 6))
    calls = Mock()
    calls.validate.side_effect = validate_controller_config
    monkeypatch.setattr(model_state.DefaultModelState, "__init__", calls.parent)
    monkeypatch.setattr(model_state, "validate_controller_config", calls.validate)
    monkeypatch.setitem(
        sys.modules,
        "vllm_rlt.models.inkling2.controller",
        SimpleNamespace(configure_model_controllers=calls.bind),
    )
    model = SimpleNamespace(model=object())
    if unsupported:
        with pytest.raises(ValueError, match="Controller BI BMM"):
            model_state.LoopInklingModelState(cfg, model, None, device)
        calls.bind.assert_not_called()
    else:
        model_state.LoopInklingModelState(cfg, model, None, device)
        calls.bind.assert_called_once_with(model.model, device)
    expected = ["parent", "validate"] if unsupported else ["parent", "validate", "bind"]
    assert [c[0] for c in calls.mock_calls] == expected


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


def meta_model():
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer

    layers = [None] * 6
    with torch.device("meta"):
        for _ in range(12):
            layer = Inkling2LoopDecoderLayer.__new__(Inkling2LoopDecoderLayer)
            torch.nn.Module.__init__(layer)
            layer.register_buffer("controller_down", torch.empty(4, 64, 4608, dtype=torch.bfloat16))
            layer.register_buffer(
                "controller_gain_forget", torch.empty(4, 4608, 64, dtype=torch.bfloat16)
            )
            layers.append(layer)
    return SimpleNamespace(loop_core=range(6, 18), layers=layers)


def test_binding_preserves_layers_and_rejects_partial_install():
    from vllm.models.inkling2.nvidia.loop import Inkling2LoopDecoderLayer

    from vllm_rlt.models.inkling2.controller import configure_model_controllers

    a, b = meta_model(), meta_model()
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


def test_native_controller_weight_views_survive_binding(monkeypatch):
    from vllm.models.inkling2.nvidia.loop import Inkling2DecoderLayer, Inkling2LoopDecoderLayer

    from vllm_rlt.models.inkling2.controller import configure_model_controllers

    # Construct only the upstream controller portion of each layer.
    monkeypatch.setattr(
        Inkling2DecoderLayer,
        "__init__",
        lambda self, *args, **kwargs: torch.nn.Module.__init__(self),
    )
    cfg = SimpleNamespace(loop_config={"gate_rank": 64}, hidden_size=2304, num_loop_passes=3)
    core = range(6, 18)
    layers = [Inkling2LoopDecoderLayer(cfg, i, None, "") for i in core]
    model = SimpleNamespace(loop_core=core, layers=[None] * 6 + layers)

    def snapshot(layer):
        layer.process_weights_after_loading()
        for i, ctrl in enumerate(layer.controllers.values()):
            assert (
                ctrl.forget_weight.data_ptr() == layer.controller_gain_forget[i, 2304:].data_ptr()
            )
        return (
            tuple(layer.state_dict()),
            [
                (
                    name,
                    id(t),
                    t.untyped_storage().data_ptr(),
                    t.storage_offset(),
                    t.stride(),
                    t.shape,
                    t.dtype,
                )
                for name, t in [*layer.named_buffers(), *layer.named_parameters()]
            ],
        )

    before = [snapshot(layer) for layer in layers]
    configure_model_controllers(model, torch.device("cpu"))
    assert all(model.layers[i] is layer for i, layer in zip(core, layers))
    assert [snapshot(layer) for layer in layers] == before


@pytest.mark.parametrize("fault", ["shape", "dtype", "type", "override"])
def test_bad_final_layer_keeps_mixed_binding_state_atomic(fault):
    from vllm_rlt.models.inkling2.controller import configure_model_controllers

    device = torch.device("meta")
    model = meta_model()
    layers = model.layers[6:]
    configure_model_controllers(model, device)
    first = layers[0].blend
    for layer in layers[1:]:
        del layer.blend
    last = layers[-1]
    if fault == "shape":
        last.controller_gain_forget = last.controller_gain_forget[:3]
    elif fault == "dtype":
        last.controller_down = last.controller_down.float()
    elif fault == "type":
        model.layers[-1] = object()
    else:
        last.blend = lambda *args: None
    with pytest.raises(ValueError):
        configure_model_controllers(model, device)
    assert first is layers[0].blend
    assert all("blend" not in vars(layer) for layer in layers[1:-1])
