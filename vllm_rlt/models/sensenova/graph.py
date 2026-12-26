"""Model-owned CUDA Graph inputs for SenseNova's exact-size decode batches."""

from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder

from vllm_rlt.worker.cuda_graph import LoopGraphCapture


class SenseNovaGraphCapture(LoopGraphCapture):
    # Each row owns a live GDN state. Replay only exact-size decode batches.
    supports_decode_padding = False
    supports_piecewise = False

    def __init__(self, attn_groups):
        self.attn_groups = attn_groups

    def capture_positions(self, runner, requests, tokens):
        return runner.model_state.prepare_dummy_inputs(requests, tokens).get(
            "positions", runner.input_buffers.positions[:tokens]
        )

    def piecewise_metadata(self, metadata, max_reqs, persistent_storage):
        raise ValueError("SenseNova supports FULL decode CUDA Graphs")

    def persistent_metadata_storage(self) -> set[int]:
        # The Triton builder owns this scratch for the lifetime of the KV cache.
        # Each attention op produces and consumes it on the model stream.
        storage: set[int] = set()
        for groups in self.attn_groups:
            for group in groups:
                builder = group.get_metadata_builder()
                if isinstance(builder, TritonAttentionMetadataBuilder):
                    storage.update(
                        tensor.untyped_storage().data_ptr()
                        for tensor in (
                            builder.softmax_segm_output,
                            builder.softmax_segm_max,
                            builder.softmax_segm_expsum,
                        )
                    )
        return storage
