from abc import ABC, abstractmethod
from typing import Any

import torch

from .config import ModelConfig
from .distributed import ParallelState
from .input_batch import InputBatch


class Model(ABC):
    def __init__(
        self,
        config: ModelConfig,
        parallel_state: ParallelState,
        **kwargs,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def load_weights(self, use_dummy: bool) -> None:
        ...

    @abstractmethod
    def init_kv_cache(self) -> None:
        ...

    def optimize_and_warmup(self) -> None:
        return None

    @abstractmethod
    def add_requests(self, req_indices: list[int], request_data: list[Any]) -> None:
        ...

    @abstractmethod
    def prepare_inputs(self, input_batch: InputBatch) -> dict[str, Any]:
        ...

    @abstractmethod
    def forward(self, **kwargs) -> torch.Tensor:
        ...

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
