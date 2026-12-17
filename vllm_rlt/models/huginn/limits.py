"""Limits shared by the Huginn config, which loads at plugin registration, and its layers."""

# The checkpoint's RoPE table and block_size both stop here.
MAX_POSITIONS = 4096
