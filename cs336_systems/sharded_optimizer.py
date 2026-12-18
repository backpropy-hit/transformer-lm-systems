from typing import Any, Iterable, Type

import torch
import torch.distributed as dist
from torch.optim import Optimizer


class ShardedOptimizer(Optimizer):
    """Wraps a PyTorch Optimizer so each rank only maintains optimizer state for a shard of params."""

    def __init__(
        self,
        params: Iterable[torch.Tensor] | Iterable[dict[str, Any]],
        optimizer_cls: Type[Optimizer],
        **kwargs: Any,
    ) -> None:
        self._optimizer_cls = optimizer_cls
        self._optimizer_kwargs = kwargs
        self._world_size = dist.get_world_size() if dist.is_initialized() else 1
        self._rank = dist.get_rank() if dist.is_initialized() else 0

        self._param_to_rank: dict[int, int] = {}
        self._all_params_ordered: list[torch.Tensor] = []
        self._local_optimizer: Optimizer | None = None

        # Calls self.add_param_group() for each group in params
        super().__init__(params, kwargs)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        # Register the full param group on the outer Optimizer (so zero_grad works on all params)
        super().add_param_group(param_group)
        stored_group = self.param_groups[-1]

        local_params: list[torch.Tensor] = []
        for param in stored_group["params"]:
            pid = id(param)
            if pid not in self._param_to_rank:
                # Round-robin assignment across ranks
                owner = len(self._all_params_ordered) % self._world_size
                self._param_to_rank[pid] = owner
                self._all_params_ordered.append(param)
            if self._param_to_rank[pid] == self._rank:
                local_params.append(param)

        # Only add to the local inner optimizer if this rank actually owns params in this group
        if local_params:
            local_group = {k: v for k, v in stored_group.items() if k != "params"}
            local_group["params"] = local_params
            if self._local_optimizer is None:
                self._local_optimizer = self._optimizer_cls([local_group], **self._optimizer_kwargs)
            else:
                self._local_optimizer.add_param_group(local_group)

    @torch.no_grad()
    def step(self, closure=None, **kwargs: Any):
        loss = None
        if self._local_optimizer is not None:
            loss = self._local_optimizer.step(closure=closure, **kwargs)
        elif closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Broadcast updated parameters from each owner rank to all other ranks
        if self._world_size > 1:
            for param in self._all_params_ordered:
                src = self._param_to_rank[id(param)]
                dist.broadcast(param.data, src=src)

        return loss
