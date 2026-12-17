"""Stateless two-rank HCCL process-group bootstrap for independent services."""

from __future__ import annotations

from datetime import timedelta
from typing import Any


def init_pair_process_group(
    host: str,
    port: int,
    rank: int,
    *,
    timeout: float,
    group_name: str,
) -> Any:
    """Create an HCCL PG without changing vLLM's default process group.

    vLLM-Ascend exposes the same stateless bootstrap for its netloader. Keeping
    this small adapter local lets the plugin work from a source checkout while
    retaining the exact HCCL ``ProcessGroup`` construction used there.
    """
    try:
        from vllm_ascend.model_loader.netloader.executor.netloader_pg import (
            stateless_init_process_group,
        )
    except ImportError:
        stateless_init_process_group = _stateless_init_process_group
    return stateless_init_process_group(
        host,
        port,
        2,
        rank,
        timeout=timedelta(seconds=timeout),
        group_name=group_name,
    )


def destroy_pair_process_group(process_group: Any) -> None:
    """Release a stateless HCCL group without touching vLLM's default PG."""
    try:
        from vllm_ascend.model_loader.netloader.executor.netloader_pg import (
            destroy_stateless_process_group,
        )
    except ImportError:
        process_group.shutdown()
    else:
        destroy_stateless_process_group(process_group)


def _stateless_init_process_group(
    host: str,
    port: int,
    world_size: int,
    rank: int,
    *,
    timeout: timedelta,
    group_name: str,
) -> Any:
    """Fallback copied from the vLLM-Ascend stateless HCCL bootstrap."""
    import ipaddress

    import torch
    import torch_npu
    from torch._C._distributed_c10d import _register_process_group
    from torch.distributed import ProcessGroup, is_hccl_available
    from torch.distributed.distributed_c10d import Backend, BackendConfig, PrefixStore, _world
    from torch.distributed.rendezvous import rendezvous
    from torch_npu._C._distributed_c10d import ProcessGroupHCCL

    if not is_hccl_available():
        raise RuntimeError("HCCL is not available")
    if type(rank) is not int or rank not in (0, 1):
        raise ValueError("pair rank must be 0 or 1")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    init_method = f"tcp://[{host}]:{port}" if ":" in host else f"tcp://{host}:{port}"
    store, rank, world_size = next(rendezvous(init_method, rank, world_size, timeout=timeout))
    store.set_timeout(timeout)
    prefix_store = PrefixStore(f"{init_method}/{group_name}/", store)
    backend = Backend("hccl")
    pg = ProcessGroup(prefix_store, rank, world_size)
    pg._set_default_backend(Backend.backend_type_map[backend])
    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options._timeout = timeout
    options.global_ranks_in_group = []
    options.group_id = f"{init_method}/{group_name}/"
    hccl = ProcessGroupHCCL(prefix_store, rank, world_size, options)
    hccl._set_sequence_number_for_group()
    pg._register_backend(torch.device("npu"), ProcessGroup.BackendType.CUSTOM, hccl)
    pg._set_group_name(group_name)
    pg._set_group_desc(group_name)
    _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}
    _world.pg_map[pg] = (backend, prefix_store)
    _world.pg_names[pg] = group_name
    _world.pg_backend_config[pg] = str(BackendConfig(backend))
    _register_process_group(group_name, pg)
    return pg
