import torch


class InputBatch:
    num_tokens: int
    num_actual_tokens: int
    num_reqs: int
    num_actual_reqs: int

    cudagraph_mode: int
    uniform_token_count: int | None

    # int32[num_tokens]
    input_ids: torch.Tensor
    # int64[num_tokens]
    positions: torch.Tensor

    # int32[num_reqs + 1]
    query_start_loc: torch.Tensor
    # int32[num_reqs]
    seq_lens: torch.Tensor
    ...
