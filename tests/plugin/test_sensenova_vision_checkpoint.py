"""Optional end-to-end SenseNova image and video smoke test on a CUDA device."""

import os

import pytest


@pytest.mark.gpu
@pytest.mark.parametrize("staged", [False, True], ids=["native", "staged"])
def test_sensenova_vision_checkpoint(monkeypatch, staged):
    checkpoint = os.environ.get("SENSENOVA_TEST_CKPT")
    if not checkpoint:
        pytest.skip("Set SENSENOVA_TEST_CKPT to a local SenseNova-Loop-9B checkpoint")
    import numpy as np
    from PIL import Image
    from vllm import LLM, SamplingParams
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    from vllm_rlt.config import ASYNC_LOOP_SCHEDULER, GPU_LOOP_WORKER
    from vllm_rlt.models.sensenova.config import VL_ARCHITECTURE

    monkeypatch.setenv("VLLM_PLUGINS", "rlt")
    runner = dict(scheduler_cls=ASYNC_LOOP_SCHEDULER, worker_cls=GPU_LOOP_WORKER) if staged else {}
    model = LLM(
        checkpoint,
        dtype="bfloat16",
        generation_config="vllm",
        seed=0,
        hf_overrides={"architectures": [VL_ARCHITECTURE]},
        async_scheduling=True,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        attention_backend="TRITON_ATTN",
        max_model_len=4096,
        max_num_batched_tokens=512,
        max_num_seqs=4,
        kv_cache_memory_bytes=6 * 1024**3,
        limit_mm_per_prompt={"image": 2, "video": 1},
        skip_mm_profiling=True,
        compilation_config={
            "mode": CompilationMode.NONE,
            "cudagraph_mode": CUDAGraphMode.FULL_DECODE_ONLY,
            "decode_cudagraph_capture_request_sizes": [1, 2, 4],
        },
        **runner,
    )

    def prompt(modality, data):
        count = len(data) if isinstance(data, list) else 1
        placeholders = f"<|vision_start|><|{modality}_pad|><|vision_end|>" * count
        return {
            "prompt": (
                f"<|im_start|>user\n{placeholders}"
                "In English, list only the colors in order.<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ),
            "multi_modal_data": {modality: data},
        }

    red = Image.new("RGB", (256, 256), "red")
    blue = Image.new("RGB", (256, 256), "blue")
    green = Image.new("RGB", (768, 768), "green")
    metadata = {
        "fps": 2.0,
        "duration": 4.0,
        "total_num_frames": 8,
        "frames_indices": list(range(8)),
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    video = np.stack([np.asarray(red)] * 8)
    params = SamplingParams(temperature=0, max_tokens=16)
    requests = [
        prompt("image", red),
        prompt("image", blue),
        prompt("image", green),
        prompt("image", [blue, red]),
    ]
    results = model.generate(requests, params, use_tqdm=False)
    assert len(results[2].prompt_token_ids) > 512
    answers = [r.outputs[0].text.lower() for r in results]
    for color, answer in zip(("red", "blue", "green"), answers[:3], strict=True):
        assert color in answer
    assert answers[3].index("blue") < answers[3].index("red")
    result = model.generate([prompt("video", (video, metadata))], params, use_tqdm=False)
    assert "red" in result[0].outputs[0].text.lower()
