"""Local config for ``huginn_raven``. The Hub repository's Python files are never executed."""

from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig

from vllm_rlt.models.huginn_limits import MAX_POSITIONS


@strict
class HuginnRavenConfig(PreTrainedConfig):
    model_type = "huginn_raven"

    n_embd: int = 5280
    n_heads: int = 55
    num_key_value_heads: int = 55
    head_dim: int = 96
    intermediate_size: int = 17920
    vocab_size: int = 65536
    block_size: int = MAX_POSITIONS
    mean_recurrence: int = 32
    n_layers_in_prelude: int = 2
    n_layers_in_recurrent_block: int = 4
    n_layers_in_coda: int = 2
    rope_base: int | float = 50000.0  # the published config.json holds a JSON integer
    norm_eps: float = 1e-6
    qk_bias: bool = True
    bias: bool = False
    tie_embeddings: bool = True
    injection_type: str = "linear"
    state_init: str = "like-init"
    test_time_noise: float = 0.0
    tie_word_embeddings: bool = True

    def __post_init__(self, **kwargs):
        self.hidden_size = self.n_embd
        self.num_attention_heads = self.n_heads
        self.num_hidden_layers = (
            self.n_layers_in_prelude + self.n_layers_in_recurrent_block + self.n_layers_in_coda
        )
        # config.json has none of the maximum-length keys vLLM reads.
        self.max_position_embeddings = self.block_size
        super().__post_init__(**kwargs)

    def check_supported(self) -> None:
        """Reject a configuration the adapter does not implement."""
        checks = {
            "n_embd == n_heads * head_dim": self.n_embd == self.n_heads * self.head_dim,
            "head_dim == 96": self.head_dim == 96,
            "num_key_value_heads == n_heads": self.num_key_value_heads == self.n_heads,
            "qk_bias": self.qk_bias,
            "bias == false": not self.bias,
            "tie_embeddings": self.tie_embeddings,
            "injection_type == linear": self.injection_type == "linear",
            "state_init == like-init": self.state_init == "like-init",
            "test_time_noise == 0": self.test_time_noise == 0,
            f"block_size <= {MAX_POSITIONS}": self.block_size <= MAX_POSITIONS,
        }
        failed = [name for name, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"unsupported Huginn config: {', '.join(failed)}")
