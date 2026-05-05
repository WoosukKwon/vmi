from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class ModelConfig(ABC):
    num_layers: int
    max_model_len: int
    vocab_size: int
    hidden_states_dtype: torch.dtype

    num_kv_heads: int
    num_query_heads: int

    is_moe: bool
    num_shared_experts: int | None
    num_routed_experts: int | None
    experts_per_tok: int | None

    supports_mm: bool
    supports_pp: bool
    supports_lora: bool

    model_kwargs: dict[str, Any]  # e.g., "rms_norm_eps": 1e-05
