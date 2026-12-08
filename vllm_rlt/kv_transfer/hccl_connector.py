"""Public dynamic-import module for vLLM's V1 connector factory."""

from .kv_connector import AscendHcclConnector, HcclConnector, PDConnectorMetadata

__all__ = ["AscendHcclConnector", "HcclConnector", "PDConnectorMetadata"]
