from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.plugin._runner_helpers import _make_runner
from tests.plugin._scheduler_helpers import complete, request
from vllm_rlt.core.loop_types import LoopOp


@pytest.fixture
def ordinary_inputs(monkeypatch):
    pytest.importorskip("vllm")
    from vllm.utils import torch_utils

    from vllm_rlt.worker import input_batch

    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    if not hasattr(input_batch.triton, "next_power_of_2"):
        monkeypatch.setattr(input_batch.triton, "next_power_of_2", _next_power_of_2, raising=False)
    return _ordinary_inputs_fixture()


def _next_power_of_2(size):
    return 1 << (size - 1).bit_length()


def _ordinary_inputs_fixture():
    from vllm_rlt.worker.input_batch import SingleLogitInputBuilder

    buffers = SimpleNamespace(
        max_num_reqs=4,
        device=torch.device("cpu"),
        input_ids=torch.empty(8, dtype=torch.int32),
        positions=torch.empty(8, dtype=torch.long),
        seq_lens=torch.empty(4, dtype=torch.int32),
        query_start_loc=torch.empty(5, dtype=torch.int32),
        is_padding=torch.empty(8, dtype=torch.bool),
    )
    computed = np.array([10, 11, 12, 13], dtype=np.int32)
    requests = SimpleNamespace(
        num_computed_tokens_np=computed,
        num_computed_tokens=SimpleNamespace(gpu=torch.from_numpy(computed)),
        prefill_len=SimpleNamespace(gpu=torch.ones(4, dtype=torch.int32)),
        all_token_ids=SimpleNamespace(gpu=torch.zeros((4, 16), dtype=torch.int32)),
        last_sampled_tokens=torch.zeros(4, dtype=torch.int32),
        next_prefill_tokens=torch.zeros((1, 4), dtype=torch.int32),
    )
    builder = SingleLogitInputBuilder(buffers, requests, object())
    output = SimpleNamespace(has_structured_output_requests=False)
    return builder, output, requests


def _ordinary_state(slots=(3, 1), counts=(1, 1), *, prefill=False, req_ids=("a", "b")):
    return SimpleNamespace(
        req_ids=list(req_ids),
        num_tokens=sum(counts),
        idx_mapping_np=np.asarray(slots, dtype=np.intp),
        num_scheduled_tokens=np.asarray(counts, dtype=np.int32),
        prefill_len_np=np.ones(len(slots), dtype=np.int32),
        num_computed_prefill_tokens_np=np.ones(len(slots), dtype=np.int32),
        is_prefilling_np=np.full(len(slots), prefill),
        has_prefill=prefill,
        decode_graph_eligible=not prefill,
        prefill_runs_as_decode_np=None,
        max_seq_len_np=None,
    )


@pytest.fixture
def ordinary_runner(monkeypatch, ordinary_inputs):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    from vllm_rlt.models.inkling2.model_state import LoopInklingModelState
    from vllm_rlt.worker import input_batch

    runner = _make_runner()
    runner._loop_input_builder.single_logit_builder, _, states = ordinary_inputs
    runner.req_states = states
    states.req_id_to_index = {"a": 0, "b": 1}
    states.prefill_len.np = states.prefill_len.gpu.numpy()
    states.num_computed_prefill_tokens = np.zeros_like(states.num_computed_tokens_np)
    runner.model = SimpleNamespace(rlt_loop_ops=True)
    runner.model_state = object.__new__(LoopInklingModelState)
    runner.model_config = SimpleNamespace(rswa_window=None)
    runner.parallel_config = SimpleNamespace(world_size=1)
    runner._loop_states, runner._draft_states = {}, {}
    runner._loop_cudagraph_manager = runner._pending_loop_output = None
    runner.speculator = runner.pcp_manager = runner.ubatch_runner = runner.fast_prefill = None
    runner._decode_pipeline = runner._prefill_pipeline = False
    runner._coda_tail_moe = runner._trace_steps = runner.use_pp = False
    runner.dcp_size = runner.decode_query_len = 1
    runner._early_uva_release = True
    pages = {}
    runner.block_tables = SimpleNamespace(
        append_block_ids=lambda slot, blocks, *, overwrite: pages[slot].extend(blocks[0])
    )
    monkeypatch.setattr(input_batch, "_prepare_rows", MagicMock())
    monkeypatch.setattr(
        GPUModelRunner,
        "prepare_attn",
        lambda self, batch: (
            tuple(tuple(pages[i]) for i in batch.idx_mapping_np),
            batch.idx_mapping,
        ),
    )
    monkeypatch.setattr(
        DefaultModelState, "prepare_attn", lambda self, batch, mode, tables, *args: {"kv": tables}
    )

    def submit(output):
        # Observe invalidation before MRv2 updates any slots or checks the new row geometry.
        incoming = runner._loop_input_builder.prepared_batch
        for new in output.scheduled_new_reqs:
            slot = states.req_id_to_index[new.req_id]
            states.num_computed_tokens_np[slot] = new.num_computed_tokens
            states.prefill_len.np[slot] = len(new.prefill_token_ids)
            pages[slot] = list(new.block_ids[0])
        runner.update_requests(output)
        state, _ = runner.gather_batch_req_state(output, False)
        mode = CUDAGraphMode.NONE if state.has_prefill else CUDAGraphMode.FULL
        desc = BatchExecutionDescriptor(mode, state.num_tokens, len(state.req_ids))
        inputs = runner.prepare_inputs(output, state, desc, 0)
        tables, slots = runner.prepare_attn(inputs)
        runner.model_state.prepare_attn(inputs, mode, tables, slots, (), None)
        return incoming, runner._loop_input_builder.prepared_batch

    # Stop at input preparation so sampling cannot mask a missing scheduler invalidation.
    runner._submit_forward = submit
    return runner


def test_ordinary_decode_prepared_batch_tracks_kv_and_membership(
    scheduler_factory, ordinary_runner
):
    # Data-parallel decode schedules separate PRELUDE, CORE and CODA forwards.
    scheduler = scheduler_factory(data_parallel_size=2)
    scheduler.add_request(request("a", prompt=[1, 2], max_tokens=8))

    def run_until(op):
        for _ in range(scheduler.layout.num_loops + 2):
            output = scheduler.schedule()
            incoming, prepared = ordinary_runner.execute_model(output)
            complete(scheduler, output)
            if output.op is op:
                return output, incoming, prepared
        pytest.fail(f"scheduler did not reach {op}")

    run_until(LoopOp.PRELUDE)  # Admit the prompt.
    prelude, _, first = run_until(LoopOp.PRELUDE)
    first_metadata = first.attn_metadata
    core, incoming, reused = run_until(LoopOp.CORE)
    assert (
        prelude.scheduled_cached_reqs.new_block_ids
        == core.scheduled_cached_reqs.new_block_ids
        == [None]
    )
    assert incoming is reused is first
    assert reused.attn_metadata is first_metadata
    assert first.input_batch.num_computed_tokens_np.tolist() == [2]
    (original_page,) = scheduler._kv_cache_manager.get_block_ids("a")[0]
    assert first.attn_metadata == {"kv": ((original_page,),)}

    # A new position on the same page rebuilds live inputs, retaining the immutable slot pack.
    within_page, incoming, advanced = run_until(LoopOp.PRELUDE)
    assert within_page.scheduled_cached_reqs.new_block_ids == [None]
    assert incoming is first and advanced is not first
    assert advanced.attn_metadata is not first_metadata
    assert advanced.input_batch.num_computed_tokens_np.tolist() == [3]
    assert advanced.input_batch.idx_mapping.data_ptr() == first.input_batch.idx_mapping.data_ptr()

    packed = advanced.packed_state = MagicMock()
    boundary, incoming, grown = run_until(LoopOp.PRELUDE)
    new_page = scheduler._kv_cache_manager.get_block_ids("a")[0][1]
    assert boundary.scheduled_cached_reqs.new_block_ids == [([new_page],)]
    assert incoming is None and grown is not advanced
    packed.unpack.assert_called_once_with()
    assert grown.attn_metadata == {"kv": ((original_page, new_page),)}
    assert grown.input_batch.idx_mapping.data_ptr() == advanced.input_batch.idx_mapping.data_ptr()
    assert grown.input_batch.num_computed_tokens_np.tolist() == [4]

    run_until(LoopOp.CODA)
    scheduler.add_request(request("b", prompt=[1], max_tokens=1))
    joined, incoming, pair = run_until(LoopOp.PRELUDE)
    assert [new.req_id for new in joined.scheduled_new_reqs] == ["b"]
    assert joined.scheduled_cached_reqs.new_block_ids == [None]
    assert incoming is None and set(pair.input_batch.req_ids) == {"a", "b"}

    finished, incoming, survivor = run_until(LoopOp.PRELUDE)
    assert finished.finished_req_ids == {"b"}
    assert finished.scheduled_cached_reqs.new_block_ids == [None]
    assert incoming is None and survivor.input_batch.req_ids == ["a"]
    assert survivor.attn_metadata == grown.attn_metadata


def test_fused_lookahead_prepares_full_decode_slots_once(
    scheduler_factory, ordinary_runner, monkeypatch
):
    from vllm.config.compilation import CUDAGraphMode

    from vllm_rlt.worker.cuda_graph import LoopCudaGraphManager
    from vllm_rlt.worker.loop_execution import loop_execution

    s = scheduler_factory(async_scheduling=True)
    runner = ordinary_runner
    runner.model.rlt_chained_core = True
    for name in ("a", "b"):
        s.add_request(request(name, max_tokens=3))
    for _ in range(5):
        plan = s.schedule()
        runner.execute_model(plan)
        complete(s, plan)

    runner.parallel_config.tensor_parallel_size = 1
    runner._loop_cudagraph_manager = object.__new__(LoopCudaGraphManager)
    runner._loop_cudagraph_manager.mode = CUDAGraphMode.FULL_AND_PIECEWISE
    runner._loop_cudagraph_manager.full_decode_sizes = (4,)
    builder = runner._loop_input_builder.single_logit_builder
    tables = builder.block_tables = runner.block_tables
    tables.cp_size = tables.num_kv_cache_groups = 1
    tables.block_table_ptrs = tables.block_table_strides = torch.zeros(1, dtype=torch.int64)
    tables.block_sizes_tensor = torch.tensor([4])
    tables.slot_mapping_enabled = torch.tensor([True])
    tables.slot_mappings = torch.empty((1, 8), dtype=torch.int64)
    tables.gather_block_tables = MagicMock(return_value=(torch.zeros((4, 2)),))
    build = builder.prepare
    starts = []

    def prepare(output, state, descriptor, **kwargs):
        step = loop_execution.get()
        assert step.fused_token and step.op is LoopOp.CODA and step.is_uniform_decode
        assert (
            descriptor.cg_mode is CUDAGraphMode.FULL
            and step.num_tokens_after_padding == descriptor.num_tokens == 4
        )
        assert kwargs["prepare_decode_slots"]
        starts.append(output.scheduled_cached_reqs.num_computed_tokens)
        return build(output, state, descriptor, **kwargs)

    monkeypatch.setattr(builder, "prepare", prepare)
    first, lookahead = s.schedule(), s.schedule()
    for plan in (first, lookahead):
        _, prepared = runner.execute_model(plan)
        assert (
            prepared.input_batch.num_tokens == 2
            and prepared.input_batch.num_tokens_after_padding == 4
        )
        assert prepared.decode_slots_prepared and prepared.attn_metadata is not None
        assert prepared.attn_inputs[1].data_ptr() == tables.slot_mappings.data_ptr()
    assert starts == [[3, 3], [4, 4]] and tables.gather_block_tables.call_count == 2
    complete(s, first)
    complete(s, lookahead)


def test_ordinary_decode_pack_survives_replacement_with_an_in_flight_reader(
    monkeypatch, ordinary_inputs
):
    from vllm_rlt.worker import input_batch

    launches = []

    class PrepareRows:
        def __getitem__(self, grid):
            def launch(indices, offsets, computed, *args):
                launches.append((indices, offsets, computed.clone()))

            return launch

    monkeypatch.setattr(input_batch, "_prepare_rows", PrepareRows())
    builder, output, requests = ordinary_inputs
    narrow = SimpleNamespace(num_tokens=2, num_reqs=2)
    wide = SimpleNamespace(num_tokens=8, num_reqs=4)

    first = builder.prepare(output, _ordinary_state(), narrow)
    requests.num_computed_tokens_np[:] += 5
    reused = builder.prepare(output, _ordinary_state(req_ids=("new-a", "new-b")), wide)
    reordered = builder.prepare(output, _ordinary_state(slots=(1, 3)), narrow)

    assert reused.idx_mapping.data_ptr() == first.idx_mapping.data_ptr()
    assert reused.req_ids == ["new-a", "new-b"]
    assert reused.num_computed_tokens_np.tolist() == [18, 16]
    assert reused.query_start_loc_np.tolist() == [0, 1, 2, 2, 2]
    assert reused.query_start_loc_np.dtype == np.int32
    assert reordered.idx_mapping.data_ptr() != first.idx_mapping.data_ptr()
    assert reordered.idx_mapping.tolist() == [1, 3]
    # Read the first launch's arguments only after replay and replacement.
    assert launches[0][0].tolist() == [3, 1, 0, 0, 0]
    assert launches[0][1].tolist() == [0, 1, 2, 2, 2]
    assert launches[0][0].dtype == launches[0][1].dtype == torch.int64
    assert launches[0][2].tolist() == [10, 11, 12, 13]
    assert launches[1][2].tolist() == [15, 16, 17, 18]
    assert first.idx_mapping.tolist() == [3, 1]
    assert first.query_start_loc_np.tolist() == [0, 1, 2]


@pytest.mark.parametrize("interleave", ["prefill", "positions", "draft", "multiple_tokens"])
def test_ordinary_decode_pack_rebuilds_after_ineligible_inputs(
    monkeypatch, ordinary_inputs, interleave
):
    from vllm_rlt.worker import input_batch

    class PrepareRows:
        def __getitem__(self, grid):
            return lambda *args: None

    monkeypatch.setattr(input_batch, "_prepare_rows", PrepareRows())
    builder, output, _ = ordinary_inputs
    descriptor = SimpleNamespace(num_tokens=4, num_reqs=4)
    ordinary = _ordinary_state()
    first = builder.prepare(output, ordinary, descriptor)
    state = ordinary
    kwargs = {}
    if interleave == "prefill":
        state = _ordinary_state(prefill=True)
    elif interleave == "positions":
        kwargs["positions"] = np.array([2, 5], dtype=np.int32)
    elif interleave == "draft":
        kwargs["draft_inputs"] = (torch.zeros((4, 2), dtype=torch.long), [0, -1])
    else:
        state = _ordinary_state(counts=(2, 1))

    intervening = builder.prepare(output, state, descriptor, **kwargs)
    after = builder.prepare(output, ordinary, descriptor)
    assert (
        len(
            {
                first.idx_mapping.data_ptr(),
                intervening.idx_mapping.data_ptr(),
                after.idx_mapping.data_ptr(),
            }
        )
        == 3
    )
    assert first.idx_mapping.tolist() == after.idx_mapping.tolist() == [3, 1]
    assert after.query_start_loc_np.tolist() == [0, 1, 2, 2, 2]
