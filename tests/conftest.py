import os

import pytest
import torch


@pytest.fixture(autouse=True, scope="session")
def bounded_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def pytest_addoption(parser):
    parser.addoption("--run-gpu", action="store_true", help="Run CUDA tests on selected devices")
    parser.addoption(
        "--run-ascend-pd", action="store_true", help="Run the distributed Ascend PD tests"
    )


def pytest_collection_modifyitems(config, items):
    run_gpu = config.getoption("--run-gpu")
    if run_gpu and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise pytest.UsageError("--run-gpu requires explicit CUDA_VISIBLE_DEVICES")
    skip_gpu = pytest.mark.skip(reason="set CUDA_VISIBLE_DEVICES and use --run-gpu")
    skip_npu = pytest.mark.skip(reason="use --run-ascend-pd on a launched Ascend job")
    for item in items:
        if "gpu" in item.keywords and not run_gpu:
            item.add_marker(skip_gpu)
        if "npu" in item.keywords and not config.getoption("--run-ascend-pd"):
            item.add_marker(skip_npu)
